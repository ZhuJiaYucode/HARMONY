from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from src.models.diffusion_features import imagenet_to_unit
from src.train.common import (
    build_baseline_model,
    build_dataset,
    load_baseline_state_compatible,
    make_loader,
    move_batch,
    output_dirs,
)
from src.utils.config import get_section, load_config
from src.utils.io import torch_load, torch_save
from src.utils.memory import get_device
from src.utils.seed import set_seed
from src.utils.signals import InterruptState


DEFAULT_PROMPTS = [
    "a photo of a {}",
    "a photo containing a {}",
    "a natural image with a visible {}",
]

DEFAULT_HARD_NEGATIVE_TEMPLATES = [
    "a photo containing a {}",
    "a natural image with a visible {}",
]

VOC_CLASS_ALIASES = {
    "aeroplane": ["aeroplane", "airplane", "aircraft", "plane"],
    "bicycle": ["bicycle", "bike"],
    "bird": ["bird"],
    "boat": ["boat", "ship", "small boat"],
    "bottle": ["bottle", "drinking bottle"],
    "bus": ["bus"],
    "car": ["car", "automobile", "vehicle"],
    "cat": ["cat"],
    "chair": ["chair", "seat"],
    "cow": ["cow", "cattle"],
    "diningtable": ["dining table", "table"],
    "dog": ["dog"],
    "horse": ["horse"],
    "motorbike": ["motorbike", "motorcycle"],
    "person": ["person", "human", "man", "woman"],
    "pottedplant": ["potted plant", "plant in a pot", "house plant"],
    "sheep": ["sheep"],
    "sofa": ["sofa", "couch"],
    "train": ["train", "railway train"],
    "tvmonitor": ["tv monitor", "television", "screen"],
}

VOC_HARD_NEGATIVE_ALIASES = {
    "aeroplane": ["bird", "sky", "train"],
    "bicycle": ["motorbike", "person", "car"],
    "bird": ["aeroplane", "sky", "cat"],
    "boat": ["water", "car", "train"],
    "bottle": ["person", "dining table", "chair", "background"],
    "bus": ["car", "train", "truck"],
    "car": ["bus", "motorbike", "train"],
    "cat": ["dog", "person", "sofa"],
    "chair": ["sofa", "dining table", "person", "background"],
    "cow": ["horse", "sheep", "dog", "grass"],
    "diningtable": ["chair", "sofa", "person"],
    "dog": ["cat", "person", "sheep"],
    "horse": ["cow", "sheep", "person"],
    "motorbike": ["bicycle", "car", "person"],
    "person": ["chair", "sofa", "dog"],
    "pottedplant": ["tree", "grass", "flower", "background"],
    "sheep": ["cow", "horse", "dog", "grass"],
    "sofa": ["chair", "dining table", "person"],
    "train": ["bus", "car", "aeroplane"],
    "tvmonitor": ["person", "sofa", "dining table", "background"],
}

SUPPORTED_EVIDENCE_TYPES = {
    "denoise_mse",
    "mse_delta",
    "denoise_ratio",
    "ratio_delta",
    "cfg_response",
    "negative_error",
    "hardneg_delta",
    "hardneg_ratio",
    "hardneg_cfg_response",
    "hardneg_negative_error",
    "dec_margin",
    "dec_ratio",
    "dec_suppressed",
    "dec_cfg_margin",
    "spatial_delta",
    "spatial_ratio",
    "spatial_contrast",
}


def _normalise_class_name(name: str) -> str:
    return str(name).replace("_", " ").replace("-", " ").strip().lower()


def _semantic_neighbor_aliases(
    class_names: list[str],
    embeddings: torch.Tensor,
    top_k: int,
) -> dict[str, list[str]]:
    """Select dataset-native hard negatives from frozen text embeddings."""

    if embeddings.ndim != 2 or embeddings.shape[0] != len(class_names):
        raise ValueError("semantic hard-negative embeddings must have shape [C, D]")
    if len(class_names) < 2:
        return {str(name): ["background"] for name in class_names}

    features = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    similarity = features @ features.transpose(0, 1)
    similarity.fill_diagonal_(float("-inf"))
    k = min(max(1, int(top_k)), len(class_names) - 1)
    neighbors = similarity.topk(k=k, dim=1).indices.cpu().tolist()
    return {
        str(name): [_normalise_class_name(class_names[index]) for index in indices]
        for name, indices in zip(class_names, neighbors)
    }


def _relevance_diverse_aliases(
    aliases: list[str],
    embeddings: torch.Tensor,
    top_k: int,
    diversity_weight: float = 0.35,
) -> list[str]:
    """Select canonical, relevant, non-redundant aliases with shared MMR."""

    if embeddings.ndim != 2 or embeddings.shape[0] != len(aliases):
        raise ValueError("alias embeddings must have shape [A, D]")
    if not aliases:
        raise ValueError("at least one alias is required")
    top_k = min(max(1, int(top_k)), len(aliases))
    diversity_weight = float(diversity_weight)
    if not 0.0 <= diversity_weight <= 1.0:
        raise ValueError("diversity_weight must be in [0,1]")
    features = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    relevance = features @ features[0]
    pairwise = features @ features.transpose(0, 1)
    selected = [0]
    remaining = set(range(1, len(aliases)))
    while len(selected) < top_k and remaining:
        best = max(
            remaining,
            key=lambda index: (
                float(relevance[index])
                - diversity_weight
                * float(pairwise[index, selected].amax()),
                float(relevance[index]),
                -index,
            ),
        )
        selected.append(best)
        remaining.remove(best)
    return [aliases[index] for index in selected]


def _select_automatic_target_aliases(
    aliases: list[str],
    features: torch.Tensor | None,
    *,
    strategy: str,
    top_k: int,
    seed: int,
    class_name: str,
    diversity_weight: float = 0.35,
) -> list[str]:
    """Apply a shared, label-free query-budget control or SD selector."""

    if not aliases:
        raise ValueError("automatic alias selection requires at least one candidate")
    top_k = max(1, int(top_k))
    strategy = str(strategy).lower()
    if strategy == "class_name_repeat":
        selected = [aliases[0]] * top_k
    elif strategy == "wordnet_first":
        selected = list(aliases[:top_k])
    elif strategy == "wordnet_random":
        selected = [aliases[0]]
        remaining = list(range(1, len(aliases)))
        digest = hashlib.sha256(
            f"{int(seed)}:{_normalise_class_name(class_name)}".encode("utf-8")
        ).digest()
        generator = torch.Generator().manual_seed(
            int.from_bytes(digest[:8], byteorder="big", signed=False)
        )
        if remaining:
            order = torch.randperm(len(remaining), generator=generator).tolist()
            selected.extend(aliases[remaining[index]] for index in order[: top_k - 1])
    elif strategy == "wordnet_sd_mmr":
        if features is None:
            raise ValueError("wordnet_sd_mmr requires frozen text features")
        selected = _relevance_diverse_aliases(
            aliases,
            features,
            top_k=top_k,
            diversity_weight=diversity_weight,
        )
    elif strategy in {"wordnet", "wordnet_sd", "wordnet_sd_neighbors"}:
        if features is None:
            raise ValueError(f"{strategy} requires frozen text features")
        base_feature = features[:1]
        similarity = (features @ base_feature.transpose(0, 1)).flatten()
        order = similarity.argsort(descending=True).tolist()
        selected = [aliases[index] for index in order[:top_k]]
    else:
        raise ValueError(f"unsupported automatic alias strategy: {strategy}")
    while len(selected) < top_k:
        selected.append(selected[-1])
    return selected


def _wordnet_alias_candidates(
    class_names: list[str],
    data_path: str | Path | None,
    hyponym_depth: int = 1,
    hypernym_depth: int = 0,
    max_synsets: int = 0,
    candidate_limit: int = 64,
) -> dict[str, list[str]]:
    """Generate dataset-agnostic lexical candidates without a class table."""

    try:
        import nltk
        from nltk.corpus import wordnet as wn
    except Exception as exc:  # pragma: no cover - optional server dependency.
        raise ImportError("automatic WordNet aliases require nltk") from exc
    if data_path:
        nltk.data.path.insert(0, str(Path(data_path)))

    result: dict[str, list[str]] = {}
    for class_name in class_names:
        base = _normalise_class_name(class_name)
        if " " not in base and not wn.synsets(base.replace(" ", "_"), pos=wn.NOUN):
            split_candidates: list[tuple[float, str]] = []
            for index in range(2, len(base) - 1):
                left, right = base[:index], base[index:]
                left_synsets = wn.synsets(left)
                right_synsets = wn.synsets(right, pos=wn.NOUN)
                if not left_synsets or not right_synsets:
                    continue
                frequency = sum(
                    lemma.count()
                    for synset in (left_synsets[:3] + right_synsets[:3])
                    for lemma in synset.lemmas()[:3]
                )
                balance = min(len(left), len(right)) / max(len(left), len(right))
                split_candidates.append((float(frequency) + balance, f"{left} {right}"))
            if split_candidates:
                base = max(split_candidates, key=lambda item: item[0])[1]
        queries = [base.replace(" ", "_")]
        if " " in base:
            queries.append(base.rsplit(" ", 1)[-1])
        synsets = []
        for query in queries:
            synsets.extend(wn.synsets(query, pos=wn.NOUN))
        seen_synsets = set()
        frontier = []
        for synset in synsets:
            if synset.name() not in seen_synsets:
                seen_synsets.add(synset.name())
                frontier.append(synset)
        if int(max_synsets) > 0:
            frontier = frontier[: int(max_synsets)]
            seen_synsets = {synset.name() for synset in frontier}
        roots = list(frontier)
        expanded = list(frontier)
        for _ in range(max(0, int(hyponym_depth))):
            next_frontier = []
            for synset in frontier:
                for child in synset.hyponyms() + synset.instance_hyponyms():
                    if child.name() not in seen_synsets:
                        seen_synsets.add(child.name())
                        next_frontier.append(child)
            expanded.extend(next_frontier)
            frontier = next_frontier
        frontier = roots
        for _ in range(max(0, int(hypernym_depth))):
            next_frontier = []
            for synset in frontier:
                for parent in synset.hypernyms() + synset.instance_hypernyms():
                    if parent.name() not in seen_synsets:
                        seen_synsets.add(parent.name())
                        next_frontier.append(parent)
            expanded.extend(next_frontier)
            frontier = next_frontier

        aliases = [base]
        for synset in expanded:
            for lemma in synset.lemmas():
                alias = _normalise_class_name(lemma.name())
                words = alias.split()
                if not alias or len(words) > 4:
                    continue
                if not all(any(character.isalpha() for character in word) for word in words):
                    continue
                if alias not in aliases:
                    aliases.append(alias)
                if len(aliases) >= int(candidate_limit):
                    break
            if len(aliases) >= int(candidate_limit):
                break
        result[str(class_name)] = aliases
    return result


def _reliability_aggregate(
    stacked: torch.Tensor,
    evidence_index: int,
    temperature: float,
    uncertainty_weight: float,
) -> torch.Tensor:
    """Fuse complete view tensors with one reliability weight per image/class."""

    if stacked.ndim != 7:
        raise ValueError("stacked diffusion views must have shape [V, B, C, P, T, N, E]")
    if not 0 <= int(evidence_index) < stacked.shape[-1]:
        raise ValueError("view reliability evidence index is out of range")
    temperature = max(float(temperature), 1e-6)
    signal = stacked[..., int(evidence_index)].float()
    reduce_dims = tuple(range(3, signal.ndim))
    support = signal.mean(dim=reduce_dims)
    uncertainty = signal.std(dim=reduce_dims, unbiased=False)
    quality = support - float(uncertainty_weight) * uncertainty
    quality = quality - quality.mean(dim=0, keepdim=True)
    quality_scale = quality.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    weights = torch.softmax((quality / quality_scale) / temperature, dim=0).to(dtype=stacked.dtype)
    weights = weights.view(*weights.shape, 1, 1, 1, 1)
    return (stacked * weights).sum(dim=0)


def _adaptive_spatial_pool(values: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Pool a spatial response without assuming a fixed object size."""

    if values.ndim < 2:
        raise ValueError("spatial evidence must have at least two dimensions")
    temperature = max(float(temperature), 1e-6)
    flat = values.float().flatten(start_dim=-2)
    centered = flat - flat.mean(dim=-1, keepdim=True)
    scale = flat.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    weights = torch.softmax((centered / scale) / temperature, dim=-1)
    return (weights * flat).sum(dim=-1)


def _diffusion_prediction_target(
    scheduler: Any,
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: int | torch.Tensor,
) -> torch.Tensor:
    """Return the training target in the scheduler's native parameterization."""

    scheduler_config = getattr(scheduler, "config", {})
    if isinstance(scheduler_config, dict):
        prediction_type = scheduler_config.get("prediction_type", "epsilon")
    else:
        prediction_type = getattr(scheduler_config, "prediction_type", "epsilon")
    prediction_type = str(prediction_type).lower()
    if prediction_type == "epsilon":
        return noise
    if prediction_type == "sample":
        return clean_latents
    if prediction_type != "v_prediction":
        raise ValueError(
            f"Unsupported diffusion scheduler prediction_type={prediction_type!r}"
        )

    timestep_tensor = torch.as_tensor(
        timesteps,
        device=clean_latents.device,
        dtype=torch.long,
    )
    alphas_cumprod = scheduler.alphas_cumprod.to(
        device=clean_latents.device,
        dtype=clean_latents.dtype,
    )
    alpha = alphas_cumprod[timestep_tensor]
    while alpha.ndim < clean_latents.ndim:
        alpha = alpha.unsqueeze(-1)
    return alpha.sqrt() * noise - (1.0 - alpha).sqrt() * clean_latents


def _evidence_cache_signature(
    score_config: dict[str, Any],
    dataset_config: dict[str, Any],
    class_names: list[str],
) -> str:
    score_payload = dict(score_config)
    for key in (
        "splits",
        "reuse_completed_splits",
        "normalization_train_run",
        "eval_file_override",
        "val_file_override",
        "test_file_override",
    ):
        score_payload.pop(key, None)
    if score_payload.get("model_variant") is None:
        score_payload.pop("model_variant", None)
    payload = {
        "score": score_payload,
        "dataset": dict(dataset_config),
        "class_names": list(class_names),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _evidence_cache_path(run: str | Path, split: str) -> Path:
    path = Path(run)
    if path.suffix == ".pt":
        return path
    feature_dir = path if path.name == "features" else path / "features"
    return feature_dir / f"diffusion_scores_{split}.pt"


def _superset_normalization_signature(
    score_config: dict[str, Any],
    dataset_config: dict[str, Any],
    class_names: list[str],
    source_class_indices: list[int],
) -> str | None:
    source_indices = [int(value) for value in source_class_indices]
    if source_indices != list(range(len(class_names))):
        return None
    source_config = dict(score_config)
    source_config["score_class_group"] = "all"
    source_config["score_class_indices"] = source_indices
    return _evidence_cache_signature(source_config, dataset_config, class_names)


def _aliases_for_class(name: str, config: dict[str, Any]) -> list[str]:
    canonical = _normalise_class_name(name).replace(" ", "")
    aliases_cfg = config.get("class_aliases", False)
    if isinstance(aliases_cfg, dict):
        aliases = aliases_cfg.get(name) or aliases_cfg.get(canonical) or aliases_cfg.get(_normalise_class_name(name))
        values = [str(alias) for alias in aliases] if aliases else [_normalise_class_name(name)]
    elif bool(aliases_cfg):
        values = VOC_CLASS_ALIASES.get(canonical, [_normalise_class_name(name)])
    else:
        values = [_normalise_class_name(name)]

    max_aliases = int(config.get("max_aliases_per_class", len(values)))
    max_aliases = max(1, max_aliases)
    values = values[:max_aliases]
    while len(values) < max_aliases:
        values.append(values[-1])
    return values


def _build_class_prompts(
    class_names: list[str],
    config: dict[str, Any],
) -> tuple[list[list[str]], list[str], int]:
    prompt_templates = [str(p) for p in config.get("prompts", DEFAULT_PROMPTS)]
    pairing = str(config.get("prompt_pairing", "cartesian")).lower()
    if pairing not in {"cartesian", "aligned"}:
        raise ValueError("diffusion_score.prompt_pairing must be cartesian or aligned")
    class_prompts: list[list[str]] = []
    for name in class_names:
        aliases = _aliases_for_class(name, config)
        if pairing == "aligned":
            count = max(len(aliases), len(prompt_templates))
            prompts = [
                prompt_templates[index % len(prompt_templates)].format(
                    aliases[index % len(aliases)]
                )
                for index in range(count)
            ]
        else:
            prompts = [template.format(alias) for alias in aliases for template in prompt_templates]
        class_prompts.append(prompts)
    num_prompts = len(class_prompts[0]) if class_prompts else 0
    flat = [prompt for prompts in class_prompts for prompt in prompts]
    return class_prompts, flat, num_prompts


def _hard_negative_aliases_for_class(name: str, config: dict[str, Any]) -> list[str]:
    canonical = _normalise_class_name(name).replace(" ", "")
    aliases_cfg = config.get("hard_negative_aliases", {})
    aliases = None
    if isinstance(aliases_cfg, dict):
        aliases = aliases_cfg.get(name) or aliases_cfg.get(canonical) or aliases_cfg.get(_normalise_class_name(name))
    if aliases is None:
        aliases = VOC_HARD_NEGATIVE_ALIASES.get(canonical, ["background"])
    values = [str(alias) for alias in aliases] if aliases else ["background"]
    max_aliases = int(config.get("max_hard_negative_aliases_per_class", len(values)))
    max_aliases = max(1, max_aliases)
    values = values[:max_aliases]
    while len(values) < max_aliases:
        values.append(values[-1])
    return values


def _build_hard_negative_prompts(
    class_names: list[str],
    config: dict[str, Any],
    target_prompts_per_class: int,
) -> tuple[list[list[str]], list[str]]:
    prompt_templates = [str(p) for p in config.get("hard_negative_prompts", DEFAULT_HARD_NEGATIVE_TEMPLATES)]
    if not prompt_templates:
        prompt_templates = list(DEFAULT_HARD_NEGATIVE_TEMPLATES)
    class_prompts: list[list[str]] = []
    pairing = str(
        config.get("hard_negative_prompt_pairing", config.get("prompt_pairing", "cartesian"))
    ).lower()
    if pairing not in {"cartesian", "aligned"}:
        raise ValueError(
            "diffusion_score.hard_negative_prompt_pairing must be cartesian or aligned"
        )
    for name in class_names:
        aliases = _hard_negative_aliases_for_class(name, config)
        if pairing == "aligned":
            count = max(len(aliases), len(prompt_templates))
            prompts = [
                prompt_templates[index % len(prompt_templates)].format(
                    aliases[index % len(aliases)]
                )
                for index in range(count)
            ]
        elif bool(config.get("interleave_hard_negative_aliases", False)):
            prompts = [template.format(alias) for template in prompt_templates for alias in aliases]
        else:
            prompts = [template.format(alias) for alias in aliases for template in prompt_templates]
        if not prompts:
            prompts = ["a photo containing background"]
        prompts = [prompts[idx % len(prompts)] for idx in range(target_prompts_per_class)]
        class_prompts.append(prompts)
    flat = [prompt for prompts in class_prompts for prompt in prompts]
    return class_prompts, flat


class DiffusionEvidenceScorer:
    def __init__(
        self,
        config: dict[str, Any],
        class_names: list[str],
        device: torch.device,
        full_config: dict[str, Any] | None = None,
    ) -> None:
        try:
            from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
            from transformers import CLIPTextModel, CLIPTokenizer
        except Exception as exc:  # pragma: no cover - optional dependency path.
            raise ImportError("Diffusion evidence scoring requires diffusers and transformers.") from exc

        self.device = device
        self.full_config = full_config or {}
        self.class_names = list(class_names)
        self.timesteps = [int(t) for t in config.get("timesteps", [50, 250, 500])]
        self.trajectory_mode = str(
            config.get("trajectory_mode", "independent")
        ).lower()
        if self.trajectory_mode not in {"independent", "linked_markov"}:
            raise ValueError(
                "diffusion_score.trajectory_mode must be independent or linked_markov"
            )
        if self.trajectory_mode == "linked_markov" and self.timesteps != sorted(
            set(self.timesteps)
        ):
            raise ValueError(
                "linked_markov timesteps must be strictly increasing and unique"
            )
        self.condition_noise_mode = str(
            config.get("condition_noise_mode", "matched")
        ).lower()
        if self.condition_noise_mode not in {"matched", "independent"}:
            raise ValueError(
                "diffusion_score.condition_noise_mode must be matched or independent"
            )
        self.noise_samples = int(config.get("noise_samples", 1))
        self.image_size = int(config.get("image_size", 512))
        self.prompt_chunk_size = int(config.get("prompt_chunk_size", 16))
        self.empty_prompt = str(config.get("empty_prompt", ""))
        self.crop_scales = [float(value) for value in config.get("crop_scales", [1.0])]
        self.crop_positions = [str(value).lower() for value in config.get("crop_positions", ["center"])]
        self.crop_aggregate = str(config.get("crop_aggregate", "max")).lower()
        if self.crop_aggregate not in {"max", "mean", "stack", "reliability"}:
            raise ValueError("diffusion_score.crop_aggregate must be max, mean, stack, or reliability")
        requested_types = [str(name) for name in config.get("evidence_types", ["denoise_mse"])]
        self.evidence_types = [name for name in requested_types if name in SUPPORTED_EVIDENCE_TYPES]
        ignored = [name for name in requested_types if name not in SUPPORTED_EVIDENCE_TYPES]
        if ignored:
            print(f"[diffusion_score_cache] unsupported evidence types ignored: {ignored}", flush=True)
        if not self.evidence_types:
            self.evidence_types = ["denoise_mse"]
        self.use_hard_negatives = bool(config.get("use_hard_negatives", False)) or any(
            name.startswith("hardneg_") or name.startswith("dec_") or name == "spatial_contrast"
            for name in self.evidence_types
        )
        self.spatial_pool_temperature = float(config.get("spatial_pool_temperature", 1.0))
        self.dtype = torch.float16 if bool(config.get("fp16", True)) and device.type == "cuda" else torch.float32
        self.generator = torch.Generator(device=device).manual_seed(int(config.get("seed", 42)))
        self.unet_forward_calls = 0
        self.unet_latent_evaluations = 0
        self.vae_encoded_images = 0
        model_id = str(config.get("model_id", "runwayml/stable-diffusion-v1-5"))
        model_variant = config.get("model_variant", config.get("variant"))
        model_variant = str(model_variant) if model_variant else None
        single_file_path = config.get("single_file_path")
        text_encoder_model_id = config.get("text_encoder_model_id")
        component_kwargs: dict[str, Any] = {"torch_dtype": self.dtype}
        if model_variant is not None:
            component_kwargs["variant"] = model_variant

        if single_file_path:
            checkpoint_path = Path(single_file_path)
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Stable Diffusion single-file checkpoint not found: {checkpoint_path}")
            if text_encoder_model_id:
                text_encoder = CLIPTextModel.from_pretrained(text_encoder_model_id, **component_kwargs)
                tokenizer = CLIPTokenizer.from_pretrained(text_encoder_model_id)
            else:
                text_encoder = CLIPTextModel.from_pretrained(
                    model_id,
                    subfolder="text_encoder",
                    **component_kwargs,
                )
                tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
            pipeline = StableDiffusionPipeline.from_single_file(
                str(checkpoint_path),
                torch_dtype=self.dtype,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                safety_checker=None,
                requires_safety_checker=False,
            )
            self.vae = pipeline.vae.to(device=device, dtype=self.dtype)
            self.unet = pipeline.unet.to(device=device, dtype=self.dtype)
            self.scheduler = DDPMScheduler.from_config(pipeline.scheduler.config)
            self.tokenizer = pipeline.tokenizer
            self.text_encoder = pipeline.text_encoder.to(device=device, dtype=self.dtype)
            del pipeline
        else:
            self.vae = AutoencoderKL.from_pretrained(
                model_id,
                subfolder="vae",
                **component_kwargs,
            ).to(device)
            self.unet = UNet2DConditionModel.from_pretrained(
                model_id,
                subfolder="unet",
                **component_kwargs,
            ).to(device)
            self.scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
            self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
            self.text_encoder = CLIPTextModel.from_pretrained(
                model_id,
                subfolder="text_encoder",
                **component_kwargs,
            ).to(device)

        scheduler_config = getattr(self.scheduler, "config", {})
        if isinstance(scheduler_config, dict):
            self.prediction_type = str(scheduler_config.get("prediction_type", "epsilon"))
        else:
            self.prediction_type = str(getattr(scheduler_config, "prediction_type", "epsilon"))

        for module in (self.vae, self.unet, self.text_encoder):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

        automatic_alias_strategy = str(
            config.get("automatic_alias_strategy", "none")
        ).lower()
        self.automatic_class_aliases: dict[str, list[str]] = {}
        if automatic_alias_strategy == "class_name_repeat":
            top_k = max(1, int(config.get("automatic_alias_top_k", 3)))
            generated = {
                str(name): [_normalise_class_name(name)] * top_k
                for name in self.class_names
            }
            config = dict(config)
            config["class_aliases"] = generated
            config["max_aliases_per_class"] = top_k
            self.automatic_class_aliases = generated
            print(
                "[diffusion_score_cache] automatic target aliases "
                f"strategy={automatic_alias_strategy} top_k={top_k} aliases={generated}",
                flush=True,
            )
        elif automatic_alias_strategy in {
            "wordnet",
            "wordnet_first",
            "wordnet_random",
            "wordnet_sd",
            "wordnet_sd_neighbors",
            "wordnet_sd_mmr",
        }:
            candidates = _wordnet_alias_candidates(
                self.class_names,
                data_path=config.get("wordnet_data_path"),
                hyponym_depth=int(config.get("automatic_alias_hyponym_depth", 1)),
                hypernym_depth=int(config.get("automatic_alias_hypernym_depth", 0)),
                max_synsets=int(config.get("automatic_alias_max_synsets", 0)),
                candidate_limit=int(config.get("automatic_alias_candidate_limit", 64)),
            )
            top_k = max(1, int(config.get("automatic_alias_top_k", 3)))
            template = str(
                config.get("automatic_alias_similarity_prompt", "a natural photograph of a {}")
            )
            generated: dict[str, list[str]] = {}
            for name in self.class_names:
                aliases = candidates[str(name)]
                needs_features = automatic_alias_strategy not in {
                    "wordnet_first",
                    "wordnet_random",
                }
                features = None
                if needs_features:
                    prompts = [template.format(alias) for alias in aliases]
                    features = self._encode_prompt_features(prompts)
                selected = _select_automatic_target_aliases(
                    aliases,
                    features,
                    strategy=automatic_alias_strategy,
                    top_k=top_k,
                    seed=int(config.get("automatic_alias_seed", 1729)),
                    class_name=str(name),
                    diversity_weight=float(
                        config.get("automatic_alias_diversity_weight", 0.35)
                    ),
                )
                generated[str(name)] = selected
            explicit_aliases = config.get("class_aliases")
            if isinstance(explicit_aliases, dict) and explicit_aliases:
                generated.update(
                    {str(key): [str(value) for value in values] for key, values in explicit_aliases.items()}
                )
            config = dict(config)
            config["class_aliases"] = generated
            config["max_aliases_per_class"] = top_k
            self.automatic_class_aliases = generated
            print(
                "[diffusion_score_cache] automatic target aliases "
                f"strategy={automatic_alias_strategy} top_k={top_k} aliases={generated}",
                flush=True,
            )
        elif automatic_alias_strategy not in {"none", "off", "disabled"}:
            raise ValueError(
                "diffusion_score.automatic_alias_strategy must be none, "
                "class_name_repeat, wordnet_first, wordnet_random, wordnet_sd, "
                "or wordnet_sd_mmr"
            )

        self.class_prompts, prompts, self.num_prompts = _build_class_prompts(self.class_names, config)
        self.prompt_embeds = self._encode_prompts(prompts)
        self.empty_embed = self._encode_prompts([self.empty_prompt])
        if self.use_hard_negatives:
            hard_negative_config = dict(config)
            hard_negative_strategy = str(config.get("hard_negative_strategy", "configured")).lower()
            if hard_negative_strategy in {"semantic", "semantic_neighbors", "sd_text_neighbors"}:
                similarity_template = str(config.get("hard_negative_similarity_prompt", "a photo of a {}"))
                similarity_prompts = [
                    similarity_template.format(_normalise_class_name(name))
                    for name in self.class_names
                ]
                semantic_aliases = _semantic_neighbor_aliases(
                    self.class_names,
                    self._encode_prompt_features(similarity_prompts),
                    top_k=int(config.get("hard_negative_top_k", 2)),
                )
                explicit_aliases = config.get("hard_negative_aliases")
                if isinstance(explicit_aliases, dict):
                    semantic_aliases.update({str(key): list(value) for key, value in explicit_aliases.items()})
                hard_negative_config["hard_negative_aliases"] = semantic_aliases
                hard_negative_config["interleave_hard_negative_aliases"] = True
                print(
                    "[diffusion_score_cache] automatic semantic hard negatives "
                    f"strategy={hard_negative_strategy} top_k={int(config.get('hard_negative_top_k', 2))}",
                    flush=True,
                )
            elif hard_negative_strategy not in {"configured", "manual", "legacy"}:
                raise ValueError(
                    "diffusion_score.hard_negative_strategy must be configured or sd_text_neighbors"
                )
            self.hard_negative_prompts, negative_prompts = _build_hard_negative_prompts(
                self.class_names,
                hard_negative_config,
                target_prompts_per_class=self.num_prompts,
            )
            self.hard_negative_prompt_embeds = self._encode_prompts(negative_prompts)
        else:
            self.hard_negative_prompts = []
            self.hard_negative_prompt_embeds = None
        requested_class_indices = config.get("score_class_indices")
        if requested_class_indices is None:
            self.scored_class_indices = list(range(len(self.class_names)))
        else:
            self.scored_class_indices = sorted(
                {
                    int(idx)
                    for idx in requested_class_indices
                    if 0 <= int(idx) < len(self.class_names)
                }
            )
            if not self.scored_class_indices:
                raise ValueError("diffusion_score.score_class_indices did not select any valid classes")
        selected_prompt_indices = []
        selected_prompt_classes = []
        selected_prompt_slots = []
        for class_idx in self.scored_class_indices:
            for prompt_slot in range(self.num_prompts):
                selected_prompt_indices.append(class_idx * self.num_prompts + prompt_slot)
                selected_prompt_classes.append(class_idx)
                selected_prompt_slots.append(prompt_slot)
        self.selected_prompt_embeds = self.prompt_embeds[selected_prompt_indices]
        self.selected_hard_negative_prompt_embeds = (
            self.hard_negative_prompt_embeds[selected_prompt_indices]
            if self.hard_negative_prompt_embeds is not None
            else None
        )
        self.selected_prompt_classes = torch.tensor(selected_prompt_classes, device=self.device, dtype=torch.long)
        self.selected_prompt_slots = torch.tensor(selected_prompt_slots, device=self.device, dtype=torch.long)
        self.guided_crop_cfg = config.get("guided_crop") if isinstance(config.get("guided_crop"), dict) else {}
        self.guided_crop_enabled = bool(self.guided_crop_cfg.get("enabled", False))
        self.guided_crop_model = None
        guided_scales = self.guided_crop_cfg.get(
            "scales",
            self.guided_crop_cfg.get("scale", 0.55),
        )
        if isinstance(guided_scales, (list, tuple)):
            self.guided_crop_scales = [float(value) for value in guided_scales]
        else:
            self.guided_crop_scales = [float(guided_scales)]
        if not self.guided_crop_scales:
            raise ValueError("diffusion_score.guided_crop.scales cannot be empty")
        self.guided_crop_scales = [
            max(0.05, min(value, 1.0)) for value in self.guided_crop_scales
        ]
        self.guided_crop_scale = self.guided_crop_scales[0]
        self.guided_crop_top_k = max(1, int(self.guided_crop_cfg.get("top_k", 1)))
        self.guided_crop_rank_start = max(
            0,
            int(self.guided_crop_cfg.get("proposal_rank_start", 0)),
        )
        self.guided_crop_aggregate = str(self.guided_crop_cfg.get("aggregate", "max")).lower()
        if self.guided_crop_aggregate not in {"max", "mean", "reliability", "stack"}:
            raise ValueError(
                "diffusion_score.guided_crop.aggregate must be max, mean, reliability, or stack"
            )
        self.guided_crop_include_global = bool(self.guided_crop_cfg.get("include_global", False))
        self.guided_crop_global_aggregate = str(
            self.guided_crop_cfg.get("global_aggregate", self.guided_crop_aggregate)
        ).lower()
        if self.guided_crop_global_aggregate not in {"max", "mean", "reliability", "stack"}:
            raise ValueError(
                "diffusion_score.guided_crop.global_aggregate must be max, mean, reliability, or stack"
            )
        if (
            self.guided_crop_include_global
            and self.guided_crop_aggregate == "stack"
            and self.guided_crop_global_aggregate != "stack"
        ):
            raise ValueError(
                "guided scale views retained with aggregate=stack require "
                "guided_crop.global_aggregate=stack when the global view is included"
            )
        reliability_cfg = config.get("view_reliability")
        reliability_cfg = reliability_cfg if isinstance(reliability_cfg, dict) else {}
        self.view_reliability_evidence = str(reliability_cfg.get("evidence", "denoise_ratio"))
        if self.view_reliability_evidence not in self.evidence_types:
            self.view_reliability_evidence = self.evidence_types[0]
        self.view_reliability_evidence_index = self.evidence_types.index(self.view_reliability_evidence)
        self.view_reliability_temperature = float(reliability_cfg.get("temperature", 0.25))
        self.view_reliability_uncertainty_weight = float(
            reliability_cfg.get("uncertainty_weight", 0.5)
        )
        if self.guided_crop_enabled:
            checkpoint_path = self.guided_crop_cfg.get("baseline_checkpoint") or self.guided_crop_cfg.get("checkpoint")
            if not checkpoint_path:
                raise ValueError("diffusion_score.guided_crop.baseline_checkpoint is required when enabled")
            checkpoint_path = Path(str(checkpoint_path))
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"guided crop baseline checkpoint not found: {checkpoint_path}")
            self.guided_crop_model = build_baseline_model(self.full_config).to(self.device)
            checkpoint = torch_load(checkpoint_path, map_location=self.device)
            state_dict = checkpoint.get("model", checkpoint)
            skipped = load_baseline_state_compatible(self.guided_crop_model, state_dict)
            if skipped:
                print(
                    "[diffusion_score_cache] guided crop baseline loaded with compatible adaptation "
                    f"skipped={skipped[:8]}",
                    flush=True,
                )
            self.guided_crop_model.eval()
            for parameter in self.guided_crop_model.parameters():
                parameter.requires_grad_(False)
        print(
            "[diffusion_score_cache] evidence bank "
            f"classes={len(self.class_names)} prompts_per_class={self.num_prompts} "
            f"scored_classes={len(self.scored_class_indices)} "
            f"timesteps={len(self.timesteps)} noises={self.noise_samples} "
            f"trajectory_mode={self.trajectory_mode} "
            f"condition_noise_mode={self.condition_noise_mode} "
            f"prediction_type={self.prediction_type} "
            f"model_variant={model_variant or 'default'} "
            f"evidence_types={self.evidence_types} "
            f"hard_negatives={self.use_hard_negatives} "
            f"crop_scales={self.crop_scales} crop_positions={self.crop_positions} "
            f"crop_aggregate={self.crop_aggregate} "
            f"guided_crop={self.guided_crop_enabled} "
            f"guided_top_k={self.guided_crop_top_k if self.guided_crop_enabled else 0} "
            f"guided_rank_start={self.guided_crop_rank_start if self.guided_crop_enabled else 0} "
            f"guided_scales={self.guided_crop_scales if self.guided_crop_enabled else []} "
            f"guided_include_global={self.guided_crop_include_global if self.guided_crop_enabled else False} "
            f"view_reliability={self.view_reliability_evidence}"
            f"/temp={self.view_reliability_temperature}"
            f"/unc={self.view_reliability_uncertainty_weight}",
            flush=True,
        )

    def efficiency_counters(self) -> dict[str, int]:
        return {
            "unet_forward_calls": int(self.unet_forward_calls),
            "unet_latent_evaluations": int(self.unet_latent_evaluations),
            "vae_encoded_images": int(self.vae_encoded_images),
        }

    def _run_unet(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        self.unet_forward_calls += 1
        self.unet_latent_evaluations += int(latents.shape[0])
        return self.unet(
            latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
        ).sample

    def _latent_trajectory(
        self,
        latents: torch.Tensor,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        """Return noisy states and their exact marginal noise targets."""

        maximum = int(self.scheduler.config.num_train_timesteps) - 1
        timesteps = [max(0, min(int(value), maximum)) for value in self.timesteps]
        if self.trajectory_mode == "independent":
            states = []
            for timestep in timesteps:
                noise = torch.randn(
                    latents.shape,
                    generator=self.generator,
                    device=self.device,
                    dtype=latents.dtype,
                )
                alpha = self.scheduler.alphas_cumprod[timestep].to(
                    device=self.device,
                    dtype=latents.dtype,
                )
                noisy = alpha.sqrt() * latents + (1.0 - alpha).sqrt() * noise
                states.append((timestep, noisy, noise))
            return states

        states = []
        previous = latents
        previous_alpha = latents.new_tensor(1.0)
        for timestep in timesteps:
            alpha = self.scheduler.alphas_cumprod[timestep].to(
                device=self.device,
                dtype=latents.dtype,
            )
            transition_alpha = (alpha / previous_alpha).clamp(0.0, 1.0)
            increment = torch.randn(
                latents.shape,
                generator=self.generator,
                device=self.device,
                dtype=latents.dtype,
            )
            noisy = (
                transition_alpha.sqrt() * previous
                + (1.0 - transition_alpha).sqrt() * increment
            )
            marginal_scale = (1.0 - alpha).sqrt()
            if float(marginal_scale) > 0.0:
                marginal_noise = (noisy - alpha.sqrt() * latents) / marginal_scale
            else:
                marginal_noise = torch.zeros_like(latents)
            states.append((timestep, noisy, marginal_noise))
            previous = noisy
            previous_alpha = alpha
        return states

    def _condition_trajectory_pairs(
        self,
        latents: torch.Tensor,
    ) -> list[
        tuple[
            tuple[int, torch.Tensor, torch.Tensor],
            tuple[int, torch.Tensor, torch.Tensor],
        ]
    ]:
        target = self._latent_trajectory(latents)
        confounder = (
            target
            if self.condition_noise_mode == "matched"
            else self._latent_trajectory(latents)
        )
        if [item[0] for item in target] != [item[0] for item in confounder]:
            raise RuntimeError("target and confounder trajectories have different timesteps")
        return list(zip(target, confounder))

    @torch.no_grad()
    def _encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.device)
        return self.text_encoder(input_ids)[0].to(dtype=self.dtype)

    @torch.no_grad()
    def _encode_prompt_features(self, prompts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        output = self.text_encoder(tokens.input_ids.to(self.device), return_dict=True)
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            hidden = output.last_hidden_state
            positions = tokens.attention_mask.sum(dim=1).sub(1).clamp_min(0).to(self.device)
            pooled = hidden[torch.arange(hidden.shape[0], device=self.device), positions]
        return torch.nn.functional.normalize(pooled.float(), dim=-1).cpu()

    def _aggregate_view_banks(self, banks: list[torch.Tensor], mode: str) -> torch.Tensor:
        if not banks:
            raise ValueError("at least one diffusion view is required")
        if len(banks) == 1:
            return banks[0]
        if mode == "stack":
            return torch.cat(banks, dim=2)
        stacked = torch.stack(banks, dim=0)
        if mode == "mean":
            return stacked.mean(dim=0)
        if mode == "max":
            return stacked.amax(dim=0)
        if mode == "reliability":
            return _reliability_aggregate(
                stacked,
                evidence_index=self.view_reliability_evidence_index,
                temperature=self.view_reliability_temperature,
                uncertainty_weight=self.view_reliability_uncertainty_weight,
            )
        raise ValueError(f"Unsupported diffusion view aggregate: {mode}")

    def _prepare_pixels(self, image: torch.Tensor) -> torch.Tensor:
        pixels = imagenet_to_unit(image.float()).to(self.device)
        if pixels.shape[-1] != self.image_size or pixels.shape[-2] != self.image_size:
            pixels = torch.nn.functional.interpolate(
                pixels,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return (pixels * 2.0 - 1.0).to(dtype=self.dtype)

    def _pack_evidence(
        self,
        empty_error: torch.Tensor,
        class_errors: torch.Tensor,
        cfg_response: torch.Tensor,
        hardneg_errors: torch.Tensor | None = None,
        hardneg_cfg_response: torch.Tensor | None = None,
        spatial_delta: torch.Tensor | None = None,
        spatial_hardneg_delta: torch.Tensor | None = None,
        spatial_contrast: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = []
        delta = empty_error.float() - class_errors.float()
        if hardneg_errors is None:
            hardneg_errors = empty_error.float().expand_as(class_errors.float())
        if hardneg_cfg_response is None:
            hardneg_cfg_response = torch.zeros_like(cfg_response.float())
        hardneg_delta = empty_error.float() - hardneg_errors.float()
        dec_margin = delta - hardneg_delta
        spatial_delta = delta if spatial_delta is None else spatial_delta.float()
        spatial_hardneg_delta = (
            hardneg_delta if spatial_hardneg_delta is None else spatial_hardneg_delta.float()
        )
        spatial_contrast = (
            spatial_delta - spatial_hardneg_delta
            if spatial_contrast is None
            else spatial_contrast.float()
        )
        for name in self.evidence_types:
            if name in {"denoise_mse", "mse_delta"}:
                values.append(delta)
            elif name in {"denoise_ratio", "ratio_delta"}:
                values.append(delta / empty_error.float().abs().clamp_min(1e-6))
            elif name == "cfg_response":
                values.append(cfg_response.float())
            elif name == "negative_error":
                values.append(-class_errors.float())
            elif name == "hardneg_delta":
                values.append(hardneg_delta)
            elif name == "hardneg_ratio":
                values.append(hardneg_delta / empty_error.float().abs().clamp_min(1e-6))
            elif name == "hardneg_cfg_response":
                values.append(hardneg_cfg_response.float())
            elif name == "hardneg_negative_error":
                values.append(-hardneg_errors.float())
            elif name == "dec_margin":
                values.append(dec_margin)
            elif name == "dec_ratio":
                values.append(dec_margin / empty_error.float().abs().clamp_min(1e-6))
            elif name == "dec_suppressed":
                values.append(delta - hardneg_delta.clamp_min(0.0))
            elif name == "dec_cfg_margin":
                values.append(cfg_response.float() - hardneg_cfg_response.float())
            elif name == "spatial_delta":
                values.append(spatial_delta)
            elif name == "spatial_ratio":
                values.append(spatial_delta / empty_error.float().abs().clamp_min(1e-6))
            elif name == "spatial_contrast":
                values.append(spatial_contrast)
        return torch.stack(values, dim=-1)

    def _pack_flat_evidence(
        self,
        empty_error: torch.Tensor,
        class_errors: torch.Tensor,
        cfg_response: torch.Tensor,
        hardneg_errors: torch.Tensor | None = None,
        hardneg_empty_error: torch.Tensor | None = None,
        hardneg_cfg_response: torch.Tensor | None = None,
        spatial_delta: torch.Tensor | None = None,
        spatial_hardneg_delta: torch.Tensor | None = None,
        spatial_contrast: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = []
        delta = empty_error.float() - class_errors.float()
        if hardneg_errors is None:
            hardneg_errors = empty_error.float().expand_as(class_errors.float())
        if hardneg_empty_error is None:
            hardneg_empty_error = empty_error.float()
        if hardneg_cfg_response is None:
            hardneg_cfg_response = torch.zeros_like(cfg_response.float())
        hardneg_delta = hardneg_empty_error.float() - hardneg_errors.float()
        dec_margin = delta - hardneg_delta
        dec_scale = 0.5 * (
            empty_error.float().abs() + hardneg_empty_error.float().abs()
        )
        spatial_delta = delta if spatial_delta is None else spatial_delta.float()
        spatial_hardneg_delta = (
            hardneg_delta if spatial_hardneg_delta is None else spatial_hardneg_delta.float()
        )
        spatial_contrast = (
            spatial_delta - spatial_hardneg_delta
            if spatial_contrast is None
            else spatial_contrast.float()
        )
        for name in self.evidence_types:
            if name in {"denoise_mse", "mse_delta"}:
                values.append(delta)
            elif name in {"denoise_ratio", "ratio_delta"}:
                values.append(delta / empty_error.float().abs().clamp_min(1e-6))
            elif name == "cfg_response":
                values.append(cfg_response.float())
            elif name == "negative_error":
                values.append(-class_errors.float())
            elif name == "hardneg_delta":
                values.append(hardneg_delta)
            elif name == "hardneg_ratio":
                values.append(hardneg_delta / empty_error.float().abs().clamp_min(1e-6))
            elif name == "hardneg_cfg_response":
                values.append(hardneg_cfg_response.float())
            elif name == "hardneg_negative_error":
                values.append(-hardneg_errors.float())
            elif name == "dec_margin":
                values.append(dec_margin)
            elif name == "dec_ratio":
                values.append(dec_margin / dec_scale.clamp_min(1e-6))
            elif name == "dec_suppressed":
                values.append(delta - hardneg_delta.clamp_min(0.0))
            elif name == "dec_cfg_margin":
                values.append(cfg_response.float() - hardneg_cfg_response.float())
            elif name == "spatial_delta":
                values.append(spatial_delta)
            elif name == "spatial_ratio":
                values.append(spatial_delta / empty_error.float().abs().clamp_min(1e-6))
            elif name == "spatial_contrast":
                values.append(spatial_contrast)
        return torch.stack(values, dim=-1)

    def _iter_spatial_crops(self, images: torch.Tensor) -> list[torch.Tensor]:
        crops: list[torch.Tensor] = []
        height, width = int(images.shape[-2]), int(images.shape[-1])
        for scale in self.crop_scales:
            scale = max(0.05, min(float(scale), 1.0))
            crop_h = max(1, min(height, int(round(height * scale))))
            crop_w = max(1, min(width, int(round(width * scale))))
            if crop_h >= height and crop_w >= width:
                crops.append(images)
                continue
            positions = self.crop_positions or ["center"]
            for position in positions:
                if position == "center":
                    top = (height - crop_h) // 2
                    left = (width - crop_w) // 2
                elif position in {"tl", "top_left", "topleft"}:
                    top, left = 0, 0
                elif position in {"tr", "top_right", "topright"}:
                    top, left = 0, width - crop_w
                elif position in {"bl", "bottom_left", "bottomleft"}:
                    top, left = height - crop_h, 0
                elif position in {"br", "bottom_right", "bottomright"}:
                    top, left = height - crop_h, width - crop_w
                else:
                    raise ValueError(f"Unsupported diffusion_score crop position: {position}")
                crops.append(images[..., top : top + crop_h, left : left + crop_w])
        return crops or [images]

    @torch.no_grad()
    def _guided_attention(self, images: torch.Tensor) -> torch.Tensor:
        if self.guided_crop_model is None:
            raise RuntimeError("guided crop model is not initialized")
        fmap = self.guided_crop_model.backbone(images)
        _, attention = self.guided_crop_model.label_wise(fmap, return_attention=True)
        return attention.detach().float()

    def _attention_crops_for_class(
        self,
        images: torch.Tensor,
        attention: torch.Tensor,
        class_index: int,
    ) -> list[torch.Tensor]:
        height, width = int(images.shape[-2]), int(images.shape[-1])
        maps = attention[:, int(class_index)].flatten(1)
        rank_start = min(int(self.guided_crop_rank_start), max(maps.shape[1] - 1, 0))
        rank_stop = min(rank_start + int(self.guided_crop_top_k), maps.shape[1])
        top_indices = maps.topk(rank_stop, dim=1).indices[:, rank_start:rank_stop]
        grid_h = int(attention.shape[-2])
        grid_w = int(attention.shape[-1])
        crops: list[torch.Tensor] = []
        for scale in self.guided_crop_scales:
            crop_h = max(1, min(height, int(round(height * scale))))
            crop_w = max(1, min(width, int(round(width * scale))))
            for rank in range(top_indices.shape[1]):
                flat = top_indices[:, rank]
                grid_y = torch.div(flat, grid_w, rounding_mode="floor")
                grid_x = flat % grid_w
                center_y = ((grid_y.float() + 0.5) * float(height) / float(grid_h)).round().long()
                center_x = ((grid_x.float() + 0.5) * float(width) / float(grid_w)).round().long()
                tops = (center_y - crop_h // 2).clamp(0, max(height - crop_h, 0))
                lefts = (center_x - crop_w // 2).clamp(0, max(width - crop_w, 0))
                batch_crops = [
                    images[
                        idx,
                        :,
                        int(tops[idx]) : int(tops[idx]) + crop_h,
                        int(lefts[idx]) : int(lefts[idx]) + crop_w,
                    ]
                    for idx in range(images.shape[0])
                ]
                crops.append(torch.stack(batch_crops, dim=0))
        return crops

    @torch.no_grad()
    def _score_batch_single(self, images: torch.Tensor, restrict_class_index: int | None = None) -> torch.Tensor:
        pixels = self._prepare_pixels(images)
        self.vae_encoded_images += int(pixels.shape[0])
        latents = self.vae.encode(pixels).latent_dist.sample(generator=self.generator)
        latents = latents * float(getattr(self.vae.config, "scaling_factor", 0.18215))
        if restrict_class_index is None:
            prompt_embeds_bank = self.selected_prompt_embeds
            hard_negative_prompt_embeds_bank = self.selected_hard_negative_prompt_embeds
            prompt_classes = self.selected_prompt_classes
            prompt_slots = self.selected_prompt_slots
        else:
            class_index = int(restrict_class_index)
            prompt_indices = [class_index * self.num_prompts + slot for slot in range(self.num_prompts)]
            prompt_embeds_bank = self.prompt_embeds[prompt_indices]
            hard_negative_prompt_embeds_bank = (
                self.hard_negative_prompt_embeds[prompt_indices]
                if self.hard_negative_prompt_embeds is not None
                else None
            )
            prompt_classes = torch.full(
                (self.num_prompts,),
                class_index,
                device=self.device,
                dtype=torch.long,
            )
            prompt_slots = torch.arange(self.num_prompts, device=self.device, dtype=torch.long)
        bank = torch.zeros(
            images.shape[0],
            len(self.class_names),
            self.num_prompts,
            len(self.timesteps),
            self.noise_samples,
            len(self.evidence_types),
            device=self.device,
            dtype=torch.float32,
        )

        for noise_idx in range(self.noise_samples):
            for timestep_idx, (target_state, confounder_state) in enumerate(
                self._condition_trajectory_pairs(latents)
            ):
                timestep, noisy_latents, noise = target_state
                confounder_timestep, confounder_noisy, confounder_noise = (
                    confounder_state
                )
                if confounder_timestep != timestep:
                    raise RuntimeError("condition trajectories must share timesteps")
                t_empty = torch.full((latents.shape[0],), timestep, device=self.device, dtype=torch.long)
                target = _diffusion_prediction_target(
                    self.scheduler,
                    latents,
                    noise,
                    t_empty,
                )
                confounder_target = _diffusion_prediction_target(
                    self.scheduler,
                    latents,
                    confounder_noise,
                    t_empty,
                )
                empty_embed = self.empty_embed.repeat(latents.shape[0], 1, 1)
                empty_pred = self._run_unet(noisy_latents, t_empty, empty_embed)
                empty_error_map = (empty_pred.float() - target.float()).pow(2).mean(dim=1)
                empty_error = empty_error_map.mean(dim=(1, 2)).view(-1, 1, 1)
                if self.condition_noise_mode == "matched":
                    confounder_empty_pred = empty_pred
                    confounder_empty_error_map = empty_error_map
                else:
                    confounder_empty_pred = self._run_unet(
                        confounder_noisy,
                        t_empty,
                        empty_embed,
                    )
                    confounder_empty_error_map = (
                        confounder_empty_pred.float() - confounder_target.float()
                    ).pow(2).mean(dim=1)
                confounder_empty_error = confounder_empty_error_map.mean(
                    dim=(1, 2)
                ).view(-1, 1, 1)

                prompt_errors = []
                cfg_values = []
                negative_errors = []
                negative_cfg_values = []
                spatial_deltas = []
                spatial_hardneg_deltas = []
                spatial_contrasts = []
                negative_splits = (
                    hard_negative_prompt_embeds_bank.split(self.prompt_chunk_size, dim=0)
                    if hard_negative_prompt_embeds_bank is not None
                    else []
                )
                prompt_splits = prompt_embeds_bank.split(self.prompt_chunk_size, dim=0)
                for split_index, prompt_embeds in enumerate(prompt_splits):
                    chunk = prompt_embeds.shape[0]
                    effective = latents.shape[0] * chunk
                    noisy_chunk = noisy_latents.repeat_interleave(chunk, dim=0)
                    target_chunk = target.repeat_interleave(chunk, dim=0)
                    empty_chunk = empty_pred.repeat_interleave(chunk, dim=0)
                    confounder_noisy_chunk = confounder_noisy.repeat_interleave(
                        chunk,
                        dim=0,
                    )
                    confounder_target_chunk = confounder_target.repeat_interleave(
                        chunk,
                        dim=0,
                    )
                    confounder_empty_chunk = confounder_empty_pred.repeat_interleave(
                        chunk,
                        dim=0,
                    )
                    prompt_chunk = prompt_embeds.repeat(latents.shape[0], 1, 1)
                    t = torch.full((effective,), timestep, device=self.device, dtype=torch.long)
                    pred = self._run_unet(noisy_chunk, t, prompt_chunk)
                    error_map = (pred.float() - target_chunk.float()).pow(2).mean(dim=1)
                    err = error_map.mean(dim=(1, 2))
                    cfg = (pred.float() - empty_chunk.float()).pow(2).mean(dim=(1, 2, 3)).sqrt()
                    empty_error_map_chunk = empty_error_map.repeat_interleave(chunk, dim=0)
                    spatial_delta = _adaptive_spatial_pool(
                        empty_error_map_chunk - error_map,
                        temperature=self.spatial_pool_temperature,
                    )
                    err = err.view(latents.shape[0], chunk)
                    cfg = cfg.view(latents.shape[0], chunk)
                    prompt_errors.append(err)
                    cfg_values.append(cfg)
                    spatial_deltas.append(spatial_delta.view(latents.shape[0], chunk))
                    if hard_negative_prompt_embeds_bank is not None:
                        negative_prompt_embeds = negative_splits[split_index]
                        negative_chunk = negative_prompt_embeds.repeat(latents.shape[0], 1, 1)
                        negative_pred = self._run_unet(
                            confounder_noisy_chunk,
                            t,
                            negative_chunk,
                        )
                        negative_error_map = (
                            negative_pred.float() - confounder_target_chunk.float()
                        ).pow(2).mean(dim=1)
                        negative_err = negative_error_map.mean(dim=(1, 2))
                        negative_cfg = (
                            negative_pred.float() - confounder_empty_chunk.float()
                        ).pow(2).mean(dim=(1, 2, 3)).sqrt()
                        confounder_empty_error_map_chunk = (
                            confounder_empty_error_map.repeat_interleave(chunk, dim=0)
                        )
                        spatial_hardneg_delta = _adaptive_spatial_pool(
                            confounder_empty_error_map_chunk - negative_error_map,
                            temperature=self.spatial_pool_temperature,
                        )
                        if self.condition_noise_mode == "matched":
                            spatial_contrast_map = negative_error_map - error_map
                        else:
                            spatial_contrast_map = (
                                (empty_error_map_chunk - error_map)
                                - (
                                    confounder_empty_error_map_chunk
                                    - negative_error_map
                                )
                            )
                        spatial_contrast = _adaptive_spatial_pool(
                            spatial_contrast_map,
                            temperature=self.spatial_pool_temperature,
                        )
                        negative_errors.append(negative_err.view(latents.shape[0], chunk))
                        negative_cfg_values.append(negative_cfg.view(latents.shape[0], chunk))
                        spatial_hardneg_deltas.append(
                            spatial_hardneg_delta.view(latents.shape[0], chunk)
                        )
                        spatial_contrasts.append(spatial_contrast.view(latents.shape[0], chunk))
                errors = torch.cat(prompt_errors, dim=1)
                cfg_response = torch.cat(cfg_values, dim=1)
                hardneg_errors = torch.cat(negative_errors, dim=1) if negative_errors else None
                hardneg_cfg_response = torch.cat(negative_cfg_values, dim=1) if negative_cfg_values else None
                spatial_delta = torch.cat(spatial_deltas, dim=1)
                spatial_hardneg_delta = (
                    torch.cat(spatial_hardneg_deltas, dim=1) if spatial_hardneg_deltas else None
                )
                spatial_contrast = torch.cat(spatial_contrasts, dim=1) if spatial_contrasts else None
                evidence = self._pack_flat_evidence(
                    empty_error.view(-1, 1),
                    errors,
                    cfg_response,
                    hardneg_errors=hardneg_errors,
                    hardneg_empty_error=confounder_empty_error.view(-1, 1),
                    hardneg_cfg_response=hardneg_cfg_response,
                    spatial_delta=spatial_delta,
                    spatial_hardneg_delta=spatial_hardneg_delta,
                    spatial_contrast=spatial_contrast,
                )
                bank[:, prompt_classes, prompt_slots, timestep_idx, noise_idx, :] = evidence
        return bank

    @torch.no_grad()
    def score_batch(self, images: torch.Tensor) -> torch.Tensor:
        if self.guided_crop_enabled:
            return self._score_batch_guided(images)
        crops = self._iter_spatial_crops(images)
        if len(crops) == 1:
            return self._score_batch_single(crops[0])
        banks = [self._score_batch_single(crop) for crop in crops]
        if self.crop_aggregate == "stack":
            return torch.cat(banks, dim=2)
        return self._aggregate_view_banks(banks, self.crop_aggregate)

    @torch.no_grad()
    def _score_batch_guided(self, images: torch.Tensor) -> torch.Tensor:
        attention = self._guided_attention(images)
        joint_reliability = (
            self.guided_crop_include_global
            and self.guided_crop_aggregate == "reliability"
            and self.guided_crop_global_aggregate == "reliability"
        )
        global_bank = self._score_batch_single(images) if joint_reliability else None
        views_per_class = len(self.guided_crop_scales) * min(
            int(self.guided_crop_top_k),
            max(
                int(attention.shape[-2] * attention.shape[-1])
                - int(self.guided_crop_rank_start),
                1,
            ),
        )
        prompt_views = (
            self.num_prompts * views_per_class
            if self.guided_crop_aggregate == "stack"
            else self.num_prompts
        )
        output = torch.zeros(
            images.shape[0],
            len(self.class_names),
            prompt_views,
            len(self.timesteps),
            self.noise_samples,
            len(self.evidence_types),
            device=self.device,
            dtype=torch.float32,
        )
        for class_index in self.scored_class_indices:
            class_banks = [
                self._score_batch_single(crop, restrict_class_index=int(class_index))
                for crop in self._attention_crops_for_class(images, attention, int(class_index))
            ]
            if joint_reliability and global_bank is not None:
                combined = self._aggregate_view_banks(class_banks + [global_bank], "reliability")
            else:
                combined = self._aggregate_view_banks(class_banks, self.guided_crop_aggregate)
            output[:, int(class_index)] = combined[:, int(class_index)]
        if self.guided_crop_include_global and not joint_reliability:
            global_bank = self._score_batch_single(images)
            output = self._aggregate_view_banks(
                [output, global_bank],
                self.guided_crop_global_aggregate,
            )
        return output

    @torch.no_grad()
    def score_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.score_batch(image).squeeze(0)


@torch.no_grad()
def _score_split(
    scorer: DiffusionEvidenceScorer,
    loader,
    device: torch.device,
    partial_path: Path,
    save_every_batches: int = 10,
    cache_signature: str | None = None,
) -> dict[str, Any]:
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

    def score_with_oom_fallback(images: torch.Tensor) -> torch.Tensor:
        try:
            return scorer.score_batch(images).cpu()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or images.shape[0] <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            midpoint = images.shape[0] // 2
            print(
                "[diffusion_score_cache] CUDA OOM; "
                f"splitting image batch {images.shape[0]} -> {midpoint}+{images.shape[0] - midpoint}",
                flush=True,
            )
            left = score_with_oom_fallback(images[:midpoint])
            right = score_with_oom_fallback(images[midpoint:])
            return torch.cat([left, right], dim=0)

    raw_banks = []
    labels_all = []
    image_ids_all: list[str] = []
    next_sample_index = 0
    if partial_path.exists():
        partial = torch.load(partial_path, map_location="cpu")
        partial_signature = partial.get("cache_signature")
        if cache_signature and partial_signature is not None and partial_signature != cache_signature:
            raise RuntimeError(
                f"Partial diffusion evidence cache has a different signature: {partial_path}"
            )
        if partial.get("raw_evidence_bank") is not None:
            raw_banks.append(partial["raw_evidence_bank"].float())
        if partial.get("labels") is not None:
            labels_all.append(partial["labels"].bool())
        image_ids_all.extend(list(partial.get("image_ids", [])))
        next_sample_index = int(partial.get("next_sample_index", len(image_ids_all)))
        previous_efficiency = dict(partial.get("efficiency_progress", {}))
        if next_sample_index > 0 and not previous_efficiency:
            telemetry_covers_all_samples = False
        print(
            f"[diffusion_score_cache] resuming partial split from sample {next_sample_index} path={partial_path}",
            flush=True,
        )

    processed = 0
    save_every_batches = max(1, int(save_every_batches))
    batch_counter = 0

    def save_partial(current_index: int) -> None:
        payload = {
            "raw_evidence_bank": torch.cat(raw_banks, dim=0) if raw_banks else torch.empty(0),
            "labels": torch.cat(labels_all, dim=0) if labels_all else torch.empty(0, dtype=torch.bool),
            "image_ids": list(image_ids_all),
            "class_names": scorer.class_names,
            "class_prompts": scorer.class_prompts,
            "hard_negative_prompts": scorer.hard_negative_prompts,
            "automatic_class_aliases": scorer.automatic_class_aliases,
            "evidence_types": scorer.evidence_types,
            "timesteps": scorer.timesteps,
            "scored_class_indices": scorer.scored_class_indices,
            "next_sample_index": int(current_index),
            "cache_signature": cache_signature,
            "trajectory_mode": scorer.trajectory_mode,
            "condition_noise_mode": scorer.condition_noise_mode,
            "efficiency_progress": efficiency_progress(),
        }
        torch_save(payload, partial_path)
        print(f"[diffusion_score_cache] partial saved next_sample_index={current_index} path={partial_path}", flush=True)

    with InterruptState() as interrupt_state:
        for batch in tqdm(loader, desc="cache diffusion evidence scores", leave=False):
            images, labels, image_ids = move_batch(batch, device)
            batch_size = int(images.shape[0])
            if processed + batch_size <= next_sample_index:
                processed += batch_size
                continue
            if processed < next_sample_index:
                offset = next_sample_index - processed
                images = images[offset:]
                labels = labels[offset:]
                image_ids = image_ids[offset:]
                processed = next_sample_index
                batch_size = int(images.shape[0])
            raw_banks.append(score_with_oom_fallback(images))
            labels_all.append(labels.detach().cpu().bool())
            image_ids_all.extend(list(image_ids))
            processed += batch_size
            batch_counter += 1
            if batch_counter % save_every_batches == 0:
                save_partial(processed)
            if interrupt_state.requested:
                save_partial(processed)
                raise KeyboardInterrupt(f"Interrupted during diffusion score cache at sample {processed}")

    raw_evidence_bank = torch.cat(raw_banks, dim=0)
    return {
        "raw_evidence_bank": raw_evidence_bank,
        "raw_scores": raw_evidence_bank[..., 0].mean(dim=(2, 3, 4)),
        "labels": torch.cat(labels_all, dim=0),
        "image_ids": image_ids_all,
        "class_names": scorer.class_names,
        "class_prompts": scorer.class_prompts,
        "hard_negative_prompts": scorer.hard_negative_prompts,
        "automatic_class_aliases": scorer.automatic_class_aliases,
        "evidence_types": scorer.evidence_types,
        "timesteps": scorer.timesteps,
        "scored_class_indices": scorer.scored_class_indices,
        "evidence_shape": list(raw_evidence_bank.shape),
        "cache_signature": cache_signature,
        "trajectory_mode": scorer.trajectory_mode,
        "condition_noise_mode": scorer.condition_noise_mode,
        "efficiency": efficiency_progress(),
    }


def _base_dataset(dataset):
    return dataset.dataset if hasattr(dataset, "dataset") else dataset


def _normalise_evidence(payloads: dict[str, dict[str, Any]], prior_tau: float) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    train_bank = payloads["train"]["raw_evidence_bank"].float()
    mean = train_bank.mean(dim=(0, 2, 3, 4), keepdim=True)
    std = train_bank.std(dim=(0, 2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-6)
    train_labels = payloads["train"]["labels"].float()
    prior = train_labels.mean(dim=0, keepdim=True).clamp_min(1.0 / max(float(train_labels.shape[0]), 1.0))
    prior_boost = -float(prior_tau) * torch.log(prior)
    scored_class_indices = payloads["train"].get("scored_class_indices")
    scored_mask = torch.ones_like(prior)
    if scored_class_indices is not None:
        scored_mask = torch.zeros_like(prior)
        scored_mask[:, [int(idx) for idx in scored_class_indices]] = 1.0

    banks: dict[str, torch.Tensor] = {}
    for split, payload in payloads.items():
        bank = (payload["raw_evidence_bank"].float() - mean) / std
        if prior_tau:
            bank[..., 0] = bank[..., 0] + (prior_boost * scored_mask).view(1, -1, 1, 1, 1)
        banks[split] = bank.float()
    normalization = {
        "mode": "train_per_class_per_evidence_bank_zscore",
        "mean": mean.squeeze(0).squeeze(1).squeeze(1).squeeze(1).tolist(),
        "std": std.squeeze(0).squeeze(1).squeeze(1).squeeze(1).tolist(),
        "prior_tau": float(prior_tau),
        "class_prior": prior.squeeze(0).tolist(),
        "scored_class_indices": scored_class_indices,
    }
    return banks, normalization


def run(config: str | dict[str, Any], synthetic: bool = False) -> dict[str, Path]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    score_cfg = dict(get_section(cfg, "diffusion_score"))
    if not bool(score_cfg.get("enabled", False)):
        return {}
    score_cfg.setdefault("seed", int(cfg.get("seed", 42)))
    score_cfg.setdefault("model_id", get_section(cfg, "diffusion_features").get("model_id", "runwayml/stable-diffusion-v1-5"))
    score_cfg.setdefault("single_file_path", get_section(cfg, "diffusion_features").get("single_file_path"))
    inherited_model_variant = get_section(cfg, "diffusion_features").get("model_variant")
    if "model_variant" not in score_cfg and inherited_model_variant is not None:
        score_cfg["model_variant"] = inherited_model_variant
    score_cfg.setdefault("fp16", get_section(cfg, "diffusion_features").get("fp16", True))
    score_cfg.setdefault("image_size", get_section(cfg, "diffusion_features").get("image_size", 512))

    train_dataset = build_dataset(cfg, "train", synthetic=synthetic)
    base = _base_dataset(train_dataset)
    dataset_classes = getattr(base, "classes", None)
    if not dataset_classes:
        raise ValueError(
            "diffusion evidence extraction requires dataset-provided class names"
        )
    class_names = [str(name) for name in dataset_classes]
    score_class_group = str(score_cfg.get("score_class_group", "")).lower()
    if score_cfg.get("score_class_indices") is None and score_class_group:
        class_split = getattr(base, "class_split", None)
        if not class_split:
            raise ValueError("diffusion_score.score_class_group requires class_split on the train dataset")
        if score_class_group in {"tail", "tails"}:
            selected = list(class_split.get("tail", []))
        elif score_class_group in {"tail+medium", "medium+tail", "mid+tail", "tail+mid"}:
            selected = list(class_split.get("medium", [])) + list(class_split.get("tail", []))
        elif score_class_group in {"all", "full"}:
            selected = list(range(len(class_names)))
        else:
            raise ValueError(f"Unsupported diffusion_score.score_class_group={score_class_group!r}")
        score_cfg["score_class_indices"] = selected
        print(
            f"[diffusion_score_cache] score_class_group={score_class_group} "
            f"score_class_indices={selected}",
            flush=True,
        )
    scorer = DiffusionEvidenceScorer(score_cfg, class_names=class_names, device=device, full_config=cfg)
    batch_size = int(score_cfg.get("batch_size", 1))
    num_workers = int(get_section(cfg, "train_baseline").get("num_workers", 0))
    save_every_batches = int(score_cfg.get("save_every_batches", 10))
    requested_splits = score_cfg.get("splits", ["train", "val", "test"])
    if isinstance(requested_splits, str):
        requested_splits = [item.strip() for item in requested_splits.split(",") if item.strip()]
    requested_set = {str(split).lower() for split in requested_splits}
    invalid_splits = requested_set.difference({"train", "val", "test"})
    if invalid_splits:
        raise ValueError(f"Unsupported diffusion_score.splits: {sorted(invalid_splits)}")
    if not requested_set:
        raise ValueError("diffusion_score.splits must select at least one split")
    # Train evidence is always required to normalize validation or test evidence.
    required_splits = [split for split in ("train", "val", "test") if split in requested_set or split == "train"]
    reuse_completed = bool(score_cfg.get("reuse_completed_splits", False))
    cache_signature = _evidence_cache_signature(score_cfg, get_section(cfg, "dataset"), class_names)
    normalization_train_run = score_cfg.get("normalization_train_run")

    payloads: dict[str, dict[str, Any]] = {}
    for split in required_splits:
        completed_path = dirs["features"] / f"diffusion_scores_{split}.pt"
        if split == "train" and normalization_train_run:
            source_path = _evidence_cache_path(normalization_train_run, "train")
            if not source_path.exists():
                raise FileNotFoundError(
                    f"Normalization train evidence cache is missing: {source_path}"
                )
            payload = torch_load(source_path, map_location="cpu")
            source_indices = [
                int(value) for value in payload.get("scored_class_indices", [])
            ]
            requested_indices = [
                int(value) for value in score_cfg.get("score_class_indices", [])
            ]
            superset_signature = _superset_normalization_signature(
                score_cfg,
                get_section(cfg, "dataset"),
                class_names,
                source_indices,
            )
            signature_matches = payload.get("cache_signature") == cache_signature
            superset_matches = (
                payload.get("cache_signature") == superset_signature
                and set(requested_indices).issubset(source_indices)
            )
            if not signature_matches and not superset_matches:
                raise RuntimeError(
                    f"Normalization train evidence cache has a different signature: {source_path}"
                )
            if payload.get("raw_evidence_bank") is None:
                raise RuntimeError(
                    f"Normalization train evidence cache lacks raw_evidence_bank: {source_path}"
                )
            payloads[split] = payload
            print(
                "[diffusion_score_cache] split=train "
                f"external_reuse{'_superset' if superset_matches else ''} "
                f"path={source_path}",
                flush=True,
            )
            continue
        if reuse_completed and completed_path.exists():
            payload = torch_load(completed_path, map_location="cpu")
            if payload.get("cache_signature") != cache_signature:
                raise RuntimeError(
                    f"Completed diffusion evidence cache has a different signature: {completed_path}"
                )
            if payload.get("raw_evidence_bank") is None:
                raise RuntimeError(f"Completed diffusion evidence cache lacks raw_evidence_bank: {completed_path}")
            payloads[split] = payload
            print(f"[diffusion_score_cache] split={split} reused path={completed_path}", flush=True)
            continue
        print(f"[diffusion_score_cache] split={split} started", flush=True)
        scoring_cfg = cfg
        if split != "train":
            split_file_override = score_cfg.get(f"{split}_file_override")
            if split_file_override is None:
                split_file_override = score_cfg.get("eval_file_override")
            if split_file_override is not None:
                scoring_cfg = copy.deepcopy(cfg)
                scoring_cfg.setdefault("dataset", {})[f"{split}_file"] = str(split_file_override)
                print(
                    f"[diffusion_score_cache] split={split} "
                    f"file_override={split_file_override}",
                    flush=True,
                )
        dataset = train_dataset if split == "train" else build_dataset(
            scoring_cfg,
            split,
            synthetic=synthetic,
        )
        loader = make_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        partial_path = dirs["features"] / f"diffusion_scores_{split}.partial.pt"
        payload = _score_split(
            scorer,
            loader,
            device,
            partial_path=partial_path,
            save_every_batches=save_every_batches,
            cache_signature=cache_signature,
        )
        base_dataset = _base_dataset(dataset)
        if hasattr(base_dataset, "class_split"):
            payload["class_split"] = getattr(base_dataset, "class_split")
        if hasattr(base_dataset, "class_counts"):
            payload["class_counts"] = getattr(base_dataset, "class_counts")
        payloads[split] = payload

    banks, normalization = _normalise_evidence(payloads, prior_tau=float(score_cfg.get("prior_tau", 0.0)))

    paths: dict[str, Path] = {}
    for split, payload in payloads.items():
        payload["evidence_bank"] = banks[split]
        payload["scores"] = banks[split][..., 0].mean(dim=(2, 3, 4)).float()
        payload["normalization"] = normalization
        path = dirs["features"] / f"diffusion_scores_{split}.pt"
        efficiency = payload.get("efficiency")
        if isinstance(efficiency, dict):
            sample_count = int(payload["scores"].shape[0])
            efficiency = dict(efficiency)
            efficiency.update(
                {
                    "split": split,
                    "samples": sample_count,
                    "classes": int(payload["scores"].shape[1]),
                    "scored_classes": len(payload.get("scored_class_indices", [])),
                    "trajectory_mode": payload.get("trajectory_mode"),
                    "condition_noise_mode": payload.get("condition_noise_mode"),
                    "unet_latent_evaluations_per_sample": (
                        float(efficiency["unet_latent_evaluations"])
                        / max(sample_count, 1)
                    ),
                }
            )
            efficiency_path = dirs["logs"] / f"diffusion_efficiency_{split}.json"
            efficiency_path.write_text(
                json.dumps(efficiency, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            payload["efficiency"] = efficiency
            print(
                "[diffusion_score_cache] efficiency "
                f"split={split} elapsed_seconds={efficiency['elapsed_seconds']:.3f} "
                f"unet_forward_calls={efficiency['unet_forward_calls']} "
                f"unet_latent_evaluations={efficiency['unet_latent_evaluations']} "
                f"peak_memory_bytes={efficiency['peak_memory_bytes']} "
                f"path={efficiency_path}",
                flush=True,
            )
        torch_save(payload, path)
        paths[split] = path
        partial_path = dirs["features"] / f"diffusion_scores_{split}.partial.pt"
        if partial_path.exists():
            partial_path.unlink()
        print(
            f"[diffusion_score_cache] split={split} done "
            f"samples={int(payload['scores'].shape[0])} classes={int(payload['scores'].shape[1])} "
            f"evidence_shape={list(payload['evidence_bank'].shape)} path={path}",
            flush=True,
        )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc.yaml")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
