from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def imagenet_to_unit(images: torch.Tensor) -> torch.Tensor:
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0.0, 1.0)


def _pool_feature_map(features: torch.Tensor) -> torch.Tensor:
    if isinstance(features, (tuple, list)):
        features = features[0]
    while features.ndim > 2:
        features = features.mean(dim=-1)
    return features


class MockTimestepFeatureExtractor(nn.Module):
    """Deterministic timestep features for tests and CPU smoke runs."""

    def __init__(self, timesteps: list[int], feature_dim: int = 32, seed: int = 0) -> None:
        super().__init__()
        self.timesteps = [int(t) for t in timesteps]
        self.feature_dim = int(feature_dim)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.register_buffer("projection", torch.randn(12, self.feature_dim, generator=generator) * 0.2)
        offsets = torch.randn(len(self.timesteps), self.feature_dim, generator=generator) * 0.05
        self.register_buffer("offsets", offsets)

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        images = images.float()
        means = images.mean(dim=(2, 3))
        stds = images.std(dim=(2, 3), unbiased=False)
        mins = images.amin(dim=(2, 3))
        maxs = images.amax(dim=(2, 3))
        stats = torch.cat([means, stds, mins, maxs], dim=1)
        projection = self.projection.to(device=images.device, dtype=images.dtype)
        base = stats @ projection
        features = []
        for idx, timestep in enumerate(self.timesteps):
            scale = 1.0 + float(timestep) / max(max(self.timesteps), 1)
            features.append(torch.tanh(base * scale + self.offsets[idx].to(images.device, images.dtype)))
        return torch.stack(features, dim=1)


class StableDiffusionTimestepExtractor(nn.Module):
    """Frozen Stable Diffusion VAE/U-Net feature extractor.

    It extracts global average pooled U-Net mid-block activations for a fixed
    set of diffusion timesteps. The extractor intentionally returns cached
    representations only; it does not generate images.
    """

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        single_file_path: str | None = None,
        text_encoder_model_id: str | None = None,
        model_variant: str | None = None,
        timesteps: list[int] | None = None,
        image_size: int = 512,
        layer: str = "mid_up",
        prompt: str = "",
        dtype: torch.dtype = torch.float16,
        device: torch.device | str = "cuda",
        seed: int = 42,
    ) -> None:
        super().__init__()
        normalized_layer = str(layer).lower().replace("-", "_").replace("+", "_")
        if normalized_layer in {"mid", "midblock"}:
            normalized_layer = "mid_block"
        if normalized_layer in {"mid_up", "mid_up_blocks", "mid_block_up_block", "mid_block_up_blocks"}:
            normalized_layer = "mid_up"
        if normalized_layer not in {"mid_block", "up_blocks", "mid_up"}:
            raise ValueError("diffusion_features.layer must be one of: mid_block, up_blocks, mid_up")
        try:
            from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
            from transformers import CLIPTextModel, CLIPTokenizer
        except Exception as exc:  # pragma: no cover - exercised only without optional deps.
            raise ImportError(
                "Stable Diffusion feature extraction requires diffusers and transformers. "
                "Install them or set diffusion_features.backend: mock for smoke tests."
            ) from exc

        self.timesteps = [int(t) for t in (timesteps or [50, 250, 500])]
        self.image_size = int(image_size)
        self.layer = normalized_layer
        self.prompt = str(prompt)
        self.device = torch.device(device)
        self.dtype = dtype
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.model_id = str(model_id)
        self.single_file_path = str(single_file_path) if single_file_path else None
        self.text_encoder_model_id = str(text_encoder_model_id) if text_encoder_model_id else None
        self.model_variant = str(model_variant) if model_variant else None
        component_kwargs: dict[str, Any] = {"torch_dtype": dtype}
        if self.model_variant is not None:
            component_kwargs["variant"] = self.model_variant

        if self.single_file_path:
            checkpoint_path = Path(self.single_file_path)
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Stable Diffusion single-file checkpoint not found: {checkpoint_path}")
            if self.text_encoder_model_id:
                text_encoder = CLIPTextModel.from_pretrained(self.text_encoder_model_id, **component_kwargs)
                tokenizer = CLIPTokenizer.from_pretrained(self.text_encoder_model_id)
            else:
                text_encoder = CLIPTextModel.from_pretrained(
                    self.model_id,
                    subfolder="text_encoder",
                    **component_kwargs,
                )
                tokenizer = CLIPTokenizer.from_pretrained(self.model_id, subfolder="tokenizer")
            pipeline = StableDiffusionPipeline.from_single_file(
                str(checkpoint_path),
                torch_dtype=dtype,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                safety_checker=None,
                requires_safety_checker=False,
            )
            self.vae = pipeline.vae.to(device=self.device, dtype=dtype)
            self.unet = pipeline.unet.to(device=self.device, dtype=dtype)
            self.scheduler = DDPMScheduler.from_config(pipeline.scheduler.config)
            self.tokenizer = pipeline.tokenizer
            self.text_encoder = pipeline.text_encoder.to(device=self.device, dtype=dtype)
            del pipeline
        else:
            self.vae = AutoencoderKL.from_pretrained(
                self.model_id,
                subfolder="vae",
                **component_kwargs,
            ).to(self.device)
            self.unet = UNet2DConditionModel.from_pretrained(
                self.model_id,
                subfolder="unet",
                **component_kwargs,
            ).to(self.device)
            self.scheduler = DDPMScheduler.from_pretrained(self.model_id, subfolder="scheduler")
            self.tokenizer = CLIPTokenizer.from_pretrained(self.model_id, subfolder="tokenizer")
            self.text_encoder = CLIPTextModel.from_pretrained(
                self.model_id,
                subfolder="text_encoder",
                **component_kwargs,
            ).to(self.device)

        for module in (self.vae, self.unet, self.text_encoder):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def _prompt_embeddings(self, batch_size: int) -> torch.Tensor:
        tokens = self.tokenizer(
            [self.prompt] * batch_size,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.device)
        return self.text_encoder(input_ids)[0]

    def _prepare_pixels(self, images: torch.Tensor) -> torch.Tensor:
        pixels = imagenet_to_unit(images.float()).to(self.device)
        if pixels.shape[-1] != self.image_size or pixels.shape[-2] != self.image_size:
            pixels = F.interpolate(pixels, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return (pixels * 2.0 - 1.0).to(dtype=self.dtype)

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        pixels = self._prepare_pixels(images)
        prompt_embeds = self._prompt_embeddings(pixels.shape[0]).to(dtype=self.dtype)
        latents = self.vae.encode(pixels).latent_dist.sample(generator=self.generator)
        latents = latents * float(getattr(self.vae.config, "scaling_factor", 0.18215))

        features = []
        for timestep in self.timesteps:
            timestep = max(0, min(int(timestep), int(self.scheduler.config.num_train_timesteps) - 1))
            noise = torch.randn(latents.shape, generator=self.generator, device=self.device, dtype=latents.dtype)
            alpha_bar = self.scheduler.alphas_cumprod[timestep].to(device=self.device, dtype=latents.dtype)
            noisy_latents = alpha_bar.sqrt() * latents + (1.0 - alpha_bar).sqrt() * noise
            t = torch.full((latents.shape[0],), timestep, device=self.device, dtype=torch.long)
            captured: list[torch.Tensor] = []

            def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                captured.append(_pool_feature_map(output).detach().float().cpu())

            handles = []
            if self.layer in {"mid_block", "mid_up"}:
                handles.append(self.unet.mid_block.register_forward_hook(hook))
            if self.layer in {"up_blocks", "mid_up"}:
                handles.extend(block.register_forward_hook(hook) for block in self.unet.up_blocks)
            try:
                self.unet(noisy_latents, t, encoder_hidden_states=prompt_embeds)
            finally:
                for handle in handles:
                    handle.remove()
            if not captured:
                raise RuntimeError(f"Stable Diffusion U-Net hooks did not capture features for layer={self.layer}")
            features.append(torch.cat(captured, dim=-1))
        return torch.stack(features, dim=1)


def build_timestep_feature_extractor(config: dict[str, Any], device: torch.device) -> nn.Module:
    backend = str(config.get("backend", "stable_diffusion")).lower()
    timesteps = [int(t) for t in config.get("timesteps", [50, 250, 500])]
    if backend in {"mock", "synthetic"}:
        return MockTimestepFeatureExtractor(
            timesteps=timesteps,
            feature_dim=int(config.get("mock_feature_dim", config.get("feature_dim", 32))),
            seed=int(config.get("seed", 0)),
        ).to(device)
    if backend in {"stable_diffusion", "sd", "sd15"}:
        dtype = torch.float16 if bool(config.get("fp16", True)) and device.type == "cuda" else torch.float32
        return StableDiffusionTimestepExtractor(
            model_id=str(config.get("model_id", "runwayml/stable-diffusion-v1-5")),
            single_file_path=config.get("single_file_path"),
            text_encoder_model_id=config.get("text_encoder_model_id"),
            model_variant=config.get("model_variant", config.get("variant")),
            timesteps=timesteps,
            image_size=int(config.get("image_size", 512)),
            layer=str(config.get("layer", "mid_up")),
            prompt=str(config.get("prompt", "")),
            dtype=dtype,
            device=device,
            seed=int(config.get("seed", 42)),
        )
    raise ValueError(f"Unknown diffusion feature backend: {backend}")
