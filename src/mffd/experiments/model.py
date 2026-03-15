from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from mffd.models.modules import CompletionGenerator, LatentCalibrator

from .config import BenchmarkExperimentConfig


class Conv1dEncoder(nn.Module):
    def __init__(
        self,
        channels: list[int],
        kernel_sizes: list[int],
        latent_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("encoder_channels and encoder_kernel_sizes must have the same length")

        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels, kernel_size in zip(channels, kernel_sizes):
            padding = kernel_size // 2
            blocks.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.projection = nn.Identity() if channels[-1] == latent_dim else nn.Linear(channels[-1], latent_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 2:
            inputs = inputs.unsqueeze(1)
        features = self.features(inputs)
        pooled = self.pool(features).squeeze(-1)
        return self.projection(pooled)


class BenchmarkFedMCPAModel(nn.Module):
    def __init__(self, config: BenchmarkExperimentConfig) -> None:
        super().__init__()
        self.modalities = list(config.modalities.keys())
        self.latent_dim = config.model.latent_dim
        self.fusion_dim = config.model.fusion_dim

        self.encoders = nn.ModuleDict(
            {
                modality: Conv1dEncoder(
                    channels=config.model.encoder_channels,
                    kernel_sizes=config.model.encoder_kernel_sizes,
                    latent_dim=config.model.latent_dim,
                    dropout=config.model.dropout,
                )
                for modality in self.modalities
            }
        )
        self.calibrators = nn.ModuleDict(
            {
                modality: LatentCalibrator(config.model.latent_dim)
                for modality in self.modalities
            }
        )
        self.generators = nn.ModuleDict(
            {
                self.generator_key(source, target): CompletionGenerator(
                    latent_dim=config.model.latent_dim,
                    hidden_dims=config.model.generator_hidden_dims,
                    dropout=config.model.dropout,
                )
                for source in self.modalities
                for target in self.modalities
                if source != target
            }
        )
        self.fusion = nn.Sequential(
            nn.Linear(config.model.latent_dim * len(self.modalities), config.model.fusion_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
        )
        self.classifier = nn.Linear(config.model.fusion_dim, config.model.num_classes)

    @staticmethod
    def generator_key(source: str, target: str) -> str:
        return f"{source}__to__{target}"

    def _availability_from_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, bool]:
        return {
            modality: bool(batch[f"mask_{modality}"].reshape(-1)[0].item() > 0.5)
            for modality in self.modalities
        }

    def encode_modalities(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, bool]]:
        availability = self._availability_from_batch(batch)
        latents: dict[str, torch.Tensor] = {}
        for modality in self.modalities:
            if not availability[modality]:
                continue
            encoded = self.encoders[modality](batch[modality])
            latents[modality] = self.calibrators[modality](encoded)
        return latents, availability

    def _batch_size_from_batch(self, batch: dict[str, torch.Tensor]) -> int:
        return int(batch["label"].shape[0])

    def _zero_fill_modalities(
        self,
        observed_latents: dict[str, torch.Tensor],
        availability: dict[str, bool],
        batch_size: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        completed = dict(observed_latents)
        for modality in self.modalities:
            if availability[modality]:
                continue
            completed[modality] = torch.zeros(batch_size, self.latent_dim, device=device)
        return completed

    def complete_modalities(
        self,
        observed_latents: dict[str, torch.Tensor],
        availability: dict[str, bool],
        batch_size: int,
        device: torch.device,
        completion_mode: str,
    ) -> dict[str, torch.Tensor]:
        if completion_mode == "strict":
            if not all(availability.values()):
                raise ValueError("Strict mode requires all modalities to be available")
            return dict(observed_latents)

        if completion_mode == "zero":
            return self._zero_fill_modalities(observed_latents, availability, batch_size, device)

        if completion_mode != "generate":
            raise ValueError(f"Unsupported completion mode: {completion_mode}")

        completed = dict(observed_latents)
        for target in self.modalities:
            if availability[target]:
                continue

            generated = []
            for source, features in observed_latents.items():
                generated.append(self.generators[self.generator_key(source, target)](features))

            if not generated:
                completed[target] = torch.zeros(batch_size, self.latent_dim, device=device)
                continue

            completed[target] = torch.stack(generated, dim=0).mean(dim=0)
        return completed

    def fuse_latents(self, latents: dict[str, torch.Tensor]) -> torch.Tensor:
        ordered = [latents[modality] for modality in self.modalities]
        return self.fusion(torch.cat(ordered, dim=-1))

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        completion_mode: str = "generate",
    ) -> dict[str, Any]:
        batch_size = self._batch_size_from_batch(batch)
        encoded_latents, availability = self.encode_modalities(batch)
        fused_latents = self.complete_modalities(
            encoded_latents,
            availability,
            batch_size=batch_size,
            device=batch["label"].device,
            completion_mode=completion_mode,
        )
        fusion_features = self.fuse_latents(fused_latents)
        logits = self.classifier(fusion_features)
        return {
            "logits": logits,
            "fusion_features": fusion_features,
            "encoded_latents": encoded_latents,
            "fused_latents": fused_latents,
            "availability": availability,
        }

    def completion_consistency_loss(self, latents: dict[str, torch.Tensor]) -> torch.Tensor:
        losses: list[torch.Tensor] = []
        for source in self.modalities:
            for target in self.modalities:
                if source == target or source not in latents or target not in latents:
                    continue
                prediction = self.generators[self.generator_key(source, target)](latents[source])
                losses.append(F.mse_loss(prediction, latents[target]))

        if not losses:
            return torch.zeros((), device=next(self.parameters()).device)
        return torch.stack(losses).mean()

    def sample_calibrated_latents(
        self,
        modality: str,
        num_samples: int,
        device: torch.device,
    ) -> torch.Tensor:
        base = torch.randn(num_samples, self.latent_dim, device=device)
        return self.calibrators[modality](base)
