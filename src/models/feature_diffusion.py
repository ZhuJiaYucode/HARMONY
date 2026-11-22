from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    device = timesteps.device
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=device).float() / max(half - 1, 1))
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class FeatureDenoiser(nn.Module):
    def __init__(
        self,
        feature_dim: int = 256,
        num_classes: int = 20,
        hidden_dim: int = 512,
        layers: int = 3,
        time_dim: int = 128,
        class_dim: int = 64,
    ) -> None:
        super().__init__()
        self.time_dim = int(time_dim)
        self.class_embedding = nn.Embedding(num_classes, class_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        input_dim = feature_dim + time_dim + class_dim
        blocks: list[nn.Module] = []
        last_dim = input_dim
        for _ in range(max(layers - 1, 1)):
            blocks.extend([nn.Linear(last_dim, hidden_dim), nn.SiLU()])
            last_dim = hidden_dim
        blocks.append(nn.Linear(last_dim, feature_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, class_id: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim))
        c_emb = self.class_embedding(class_id.long())
        return self.net(torch.cat([z_t, t_emb, c_emb], dim=-1))


class FeatureDiffusion(nn.Module):
    def __init__(
        self,
        feature_dim: int = 256,
        num_classes: int = 20,
        timesteps: int = 50,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        hidden_dim: int = 512,
        layers: int = 3,
        time_dim: int = 128,
        class_dim: int = 64,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.timesteps = int(timesteps)
        self.denoiser = FeatureDenoiser(
            feature_dim=feature_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            layers=layers,
            time_dim=time_dim,
            class_dim=class_dim,
        )
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def q_sample(self, z0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(z0)
        alpha_bar = self.alpha_bars[t].view(-1, 1)
        return alpha_bar.sqrt() * z0 + (1.0 - alpha_bar).sqrt() * noise

    def loss(self, z0: torch.Tensor, class_id: torch.Tensor) -> torch.Tensor:
        t = torch.randint(0, self.timesteps, (z0.shape[0],), device=z0.device)
        noise = torch.randn_like(z0)
        z_t = self.q_sample(z0, t, noise)
        pred = self.denoiser(z_t, t, class_id)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(
        self,
        class_id: int | torch.Tensor,
        num_samples: int | None = None,
        steps: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        if isinstance(class_id, int):
            if num_samples is None:
                raise ValueError("num_samples is required when class_id is an int")
            class_tensor = torch.full((num_samples,), class_id, dtype=torch.long, device=device)
        else:
            class_tensor = class_id.long()
            if device is not None:
                class_tensor = class_tensor.to(device)
            num_samples = int(class_tensor.numel())

        device = class_tensor.device
        z = torch.randn(num_samples, self.feature_dim, device=device)
        steps = int(steps or self.timesteps)
        schedule = torch.linspace(self.timesteps - 1, 0, steps, device=device).round().long().unique()
        schedule = torch.sort(schedule, descending=True).values
        for t_value in schedule:
            t = torch.full((num_samples,), int(t_value.item()), device=device, dtype=torch.long)
            pred_noise = self.denoiser(z, t, class_tensor)
            beta = self.betas[t].view(-1, 1)
            alpha = self.alphas[t].view(-1, 1)
            alpha_bar = self.alpha_bars[t].view(-1, 1)
            mean = alpha.rsqrt() * (z - beta / (1.0 - alpha_bar).sqrt().clamp_min(1e-8) * pred_noise)
            if int(t_value.item()) > 0:
                z = mean + beta.sqrt() * torch.randn_like(z)
            else:
                z = mean
        return z

    @torch.no_grad()
    def sample_like(
        self,
        class_ids: torch.Tensor,
        steps: int | None = None,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        flat = class_ids.reshape(-1).long().to(device)
        samples = []
        for start in range(0, flat.numel(), chunk_size):
            samples.append(self.sample(flat[start : start + chunk_size], steps=steps))
        return torch.cat(samples, dim=0).view(*class_ids.shape, self.feature_dim)
