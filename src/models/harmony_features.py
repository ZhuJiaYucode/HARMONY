from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .diffusion_features import StableDiffusionTimestepExtractor, imagenet_to_unit


def _as_pairs(value: Any) -> list[tuple[int, int]]:
    pairs = value or [[80, 240]]
    result: list[tuple[int, int]] = []
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("trajectory_pairs must contain [lower_timestep, higher_timestep] pairs")
        lower, higher = int(item[0]), int(item[1])
        if lower < 0 or higher <= lower:
            raise ValueError(f"invalid trajectory pair: {(lower, higher)}")
        result.append((lower, higher))
    return result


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
    raise TypeError(f"could not find a tensor feature map in output type {type(output)!r}")


class MockHarmonyTokenExtractor(nn.Module):
    """Deterministic spatial trajectory tokens for tests and CPU smoke runs."""

    def __init__(
        self,
        num_levels: int = 2,
        grid_size: int = 4,
        token_dim: int = 16,
        trajectory_pairs: list[list[int]] | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.num_levels = int(num_levels)
        self.grid_size = int(grid_size)
        self.token_dim = int(token_dim)
        self.trajectory_pairs = _as_pairs(trajectory_pairs)
        self.seed = int(seed)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        projection = torch.randn(5, self.token_dim, generator=generator) / math.sqrt(5.0)
        level_offsets = torch.randn(self.num_levels, self.token_dim, generator=generator) * 0.05
        self.register_buffer("projection", projection)
        self.register_buffer("level_offsets", level_offsets)

    def _base_tokens(self, images: torch.Tensor) -> torch.Tensor:
        pixels = imagenet_to_unit(images.float())
        pooled = F.adaptive_avg_pool2d(pixels, (self.grid_size, self.grid_size))
        gray = pooled.mean(dim=1, keepdim=True)
        magnitude = pooled.square().mean(dim=1, keepdim=True).sqrt()
        local = torch.cat([pooled, gray, magnitude], dim=1).permute(0, 2, 3, 1)
        projection = self.projection.to(device=local.device, dtype=local.dtype)
        tokens = local @ projection
        tokens = tokens.flatten(1, 2)
        levels = tokens[:, None, :, :] + self.level_offsets.to(tokens)[None, :, None, :]
        return levels

    @torch.no_grad()
    def extract_trajectory(
        self,
        images: torch.Tensor,
        include_trajectory: bool = True,
        sample_seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        base = self._base_tokens(images)
        states = [base]
        timestep_values = [0]
        if include_trajectory:
            lower, higher = self.trajectory_pairs[int(sample_seed) % len(self.trajectory_pairs)]
            generator = torch.Generator(device=base.device).manual_seed(self.seed + int(sample_seed))
            lower_alpha = math.exp(-float(lower) / 500.0)
            ratio_alpha = math.exp(-float(higher - lower) / 500.0)
            lower_noise = torch.randn(base.shape, generator=generator, device=base.device, dtype=base.dtype)
            higher_noise = torch.randn(base.shape, generator=generator, device=base.device, dtype=base.dtype)
            lower_state = math.sqrt(lower_alpha) * base + math.sqrt(1.0 - lower_alpha) * lower_noise
            higher_state = (
                math.sqrt(ratio_alpha) * lower_state
                + math.sqrt(1.0 - ratio_alpha) * higher_noise
            )
            states.extend([lower_state, higher_state])
            timestep_values.extend([lower, higher])
        tokens = torch.stack(states, dim=1)
        timesteps = torch.tensor(timestep_values, device=images.device, dtype=torch.long)
        timesteps = timesteps.unsqueeze(0).expand(images.shape[0], -1).clone()
        return {"tokens": tokens, "timesteps": timesteps}


class StableDiffusionHarmonyTokenExtractor(StableDiffusionTimestepExtractor):
    """Frozen SD1.5 extractor that preserves compressed multi-level spatial tokens."""

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        single_file_path: str | None = None,
        text_encoder_model_id: str | None = None,
        image_size: int = 512,
        prompt: str = "",
        spatial_layers: list[str] | None = None,
        grid_size: int = 12,
        token_dim: int = 48,
        trajectory_pairs: list[list[int]] | None = None,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str = "cuda",
        seed: int = 42,
    ) -> None:
        super().__init__(
            model_id=model_id,
            single_file_path=single_file_path,
            text_encoder_model_id=text_encoder_model_id,
            timesteps=[0],
            image_size=image_size,
            layer="mid_block",
            prompt=prompt,
            dtype=dtype,
            device=device,
            seed=seed,
        )
        self.spatial_layer_names = list(spatial_layers or ["mid_block", "up_blocks.2"])
        self.grid_size = int(grid_size)
        self.token_dim = int(token_dim)
        self.trajectory_pairs = _as_pairs(trajectory_pairs)
        self.projection_seed = int(seed)
        self._channel_projections: dict[tuple[int, int], torch.Tensor] = {}
        self._spatial_modules = [self._resolve_module(name) for name in self.spatial_layer_names]

    @property
    def num_levels(self) -> int:
        return len(self._spatial_modules)

    def _resolve_module(self, name: str) -> nn.Module:
        normalized = str(name).strip().lower()
        if normalized == "mid_block":
            return self.unet.mid_block
        if normalized.startswith("up_blocks."):
            index = int(normalized.rsplit(".", 1)[1])
            return self.unet.up_blocks[index]
        if normalized.startswith("down_blocks."):
            index = int(normalized.rsplit(".", 1)[1])
            return self.unet.down_blocks[index]
        raise ValueError(f"unsupported spatial layer: {name}")

    def _projection(self, level: int, channels: int, feature: torch.Tensor) -> torch.Tensor:
        key = (int(level), int(channels))
        projection = self._channel_projections.get(key)
        if projection is None:
            generator = torch.Generator(device="cpu").manual_seed(
                self.projection_seed + 1009 * int(level) + 9176 * int(channels)
            )
            projection = torch.randn(channels, self.token_dim, generator=generator)
            projection = projection / math.sqrt(float(self.token_dim))
            self._channel_projections[key] = projection
        return projection.to(device=feature.device, dtype=feature.dtype)

    def _compress_map(self, feature: torch.Tensor, level: int) -> torch.Tensor:
        feature = _unwrap_feature_map(feature)
        if feature.ndim != 4:
            raise ValueError(f"captured U-Net feature must be [B, C, H, W], got {tuple(feature.shape)}")
        if feature.shape[-2] > self.grid_size or feature.shape[-1] > self.grid_size:
            feature = F.adaptive_avg_pool2d(feature, (self.grid_size, self.grid_size))
        elif feature.shape[-2:] != (self.grid_size, self.grid_size):
            feature = F.interpolate(
                feature,
                size=(self.grid_size, self.grid_size),
                mode="bilinear",
                align_corners=False,
            )
        feature = feature.permute(0, 2, 3, 1)
        feature = F.layer_norm(feature.float(), (feature.shape[-1],)).to(dtype=self.dtype)
        tokens = feature @ self._projection(level, feature.shape[-1], feature)
        return F.normalize(tokens.float(), dim=-1).to(dtype=self.dtype).flatten(1, 2)

    def _capture_state(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        captured: list[torch.Tensor | None] = [None] * self.num_levels
        handles = []
        for level, module in enumerate(self._spatial_modules):
            def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any, index: int = level) -> None:
                captured[index] = _unwrap_feature_map(output)

            handles.append(module.register_forward_hook(hook))
        try:
            self.unet(latents, timesteps, encoder_hidden_states=prompt_embeddings)
        finally:
            for handle in handles:
                handle.remove()
        if any(item is None for item in captured):
            missing = [self.spatial_layer_names[index] for index, item in enumerate(captured) if item is None]
            raise RuntimeError(f"U-Net hooks did not capture spatial layers: {missing}")
        return torch.stack(
            [self._compress_map(item, level) for level, item in enumerate(captured) if item is not None],
            dim=1,
        )

    @torch.no_grad()
    def extract_trajectory(
        self,
        images: torch.Tensor,
        include_trajectory: bool = True,
        sample_seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        pixels = self._prepare_pixels(images)
        prompt_embeddings = self._prompt_embeddings(pixels.shape[0]).to(dtype=self.dtype)
        latent_distribution = self.vae.encode(pixels).latent_dist
        latents_0 = latent_distribution.mode()
        latents_0 = latents_0 * float(getattr(self.vae.config, "scaling_factor", 0.18215))

        state_latents = [latents_0]
        timestep_values = [0]
        if include_trajectory:
            lower, higher = self.trajectory_pairs[int(sample_seed) % len(self.trajectory_pairs)]
            max_timestep = int(self.scheduler.config.num_train_timesteps) - 1
            if higher > max_timestep:
                raise ValueError(f"trajectory timestep {higher} exceeds scheduler maximum {max_timestep}")
            generator = torch.Generator(device=self.device).manual_seed(self.projection_seed + int(sample_seed))
            lower_noise = torch.randn(
                latents_0.shape,
                generator=generator,
                device=self.device,
                dtype=latents_0.dtype,
            )
            higher_noise = torch.randn(
                latents_0.shape,
                generator=generator,
                device=self.device,
                dtype=latents_0.dtype,
            )
            alpha_lower = self.scheduler.alphas_cumprod[lower].to(self.device, latents_0.dtype)
            alpha_higher = self.scheduler.alphas_cumprod[higher].to(self.device, latents_0.dtype)
            latents_lower = alpha_lower.sqrt() * latents_0 + (1.0 - alpha_lower).sqrt() * lower_noise
            conditional_alpha = (alpha_higher / alpha_lower).clamp(0.0, 1.0)
            latents_higher = (
                conditional_alpha.sqrt() * latents_lower
                + (1.0 - conditional_alpha).sqrt() * higher_noise
            )
            state_latents.extend([latents_lower, latents_higher])
            timestep_values.extend([lower, higher])

        states = []
        for state, timestep in zip(state_latents, timestep_values):
            timestep_tensor = torch.full(
                (state.shape[0],),
                int(timestep),
                device=self.device,
                dtype=torch.long,
            )
            states.append(self._capture_state(state, timestep_tensor, prompt_embeddings))
        tokens = torch.stack(states, dim=1)
        timesteps = torch.tensor(timestep_values, device=self.device, dtype=torch.long)
        timesteps = timesteps.unsqueeze(0).expand(images.shape[0], -1).clone()
        return {"tokens": tokens, "timesteps": timesteps}


def build_harmony_token_extractor(config: dict[str, Any], device: torch.device) -> nn.Module:
    backend = str(config.get("backend", "stable_diffusion")).lower()
    if backend in {"mock", "synthetic"}:
        return MockHarmonyTokenExtractor(
            num_levels=int(config.get("num_levels", len(config.get("spatial_layers", [0, 1])))),
            grid_size=int(config.get("grid_size", 4)),
            token_dim=int(config.get("token_dim", 16)),
            trajectory_pairs=config.get("trajectory_pairs"),
            seed=int(config.get("seed", 0)),
        ).to(device)
    if backend in {"stable_diffusion", "sd", "sd15"}:
        dtype = torch.float16 if bool(config.get("fp16", True)) and device.type == "cuda" else torch.float32
        return StableDiffusionHarmonyTokenExtractor(
            model_id=str(config.get("model_id", "runwayml/stable-diffusion-v1-5")),
            single_file_path=config.get("single_file_path"),
            text_encoder_model_id=config.get("text_encoder_model_id"),
            image_size=int(config.get("image_size", 512)),
            prompt=str(config.get("prompt", "")),
            spatial_layers=list(config.get("spatial_layers", ["mid_block", "up_blocks.2"])),
            grid_size=int(config.get("grid_size", 12)),
            token_dim=int(config.get("token_dim", 48)),
            trajectory_pairs=config.get("trajectory_pairs"),
            dtype=dtype,
            device=device,
            seed=int(config.get("seed", 42)),
        )
    raise ValueError(f"unknown HARMONY token backend: {backend}")

