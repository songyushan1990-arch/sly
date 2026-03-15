from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from mffd.config import ExperimentConfig

from .modules import CompletionGenerator, FusionClassifier, LatentCalibrator, ModalityEncoder


class FedMCPAModel(nn.Module):
    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.modalities = list(config.modalities.keys())
        self.latent_dim = config.model.latent_dim

        self.encoders = nn.ModuleDict(
            {
                modality: ModalityEncoder(
                    input_dim=input_dim,
                    hidden_dims=config.model.encoder_hidden_dims,
                    latent_dim=config.model.latent_dim,
                    dropout=config.model.dropout,
                )
                for modality, input_dim in config.modalities.items()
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
        self.classifier = FusionClassifier(
            input_dim=config.model.latent_dim * len(self.modalities),
            hidden_dims=config.model.fusion_hidden_dims,
            output_dim=config.model.num_classes,
            dropout=config.model.dropout,
        )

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

    def complete_modalities(
        self,
        observed_latents: dict[str, torch.Tensor],
        availability: dict[str, bool],
    ) -> dict[str, torch.Tensor]:
        completed = dict(observed_latents)
        for target in self.modalities:
            if availability[target]:
                continue

            generated = []
            for source, features in observed_latents.items():
                generated.append(self.generators[self.generator_key(source, target)](features))

            if not generated:
                raise ValueError("At least one observed modality is required for completion")

            completed[target] = torch.stack(generated, dim=0).mean(dim=0)
        return completed

    def fuse_latents(self, latents: dict[str, torch.Tensor]) -> torch.Tensor:
        ordered = [latents[modality] for modality in self.modalities]
        return torch.cat(ordered, dim=-1)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        allow_completion: bool,
    ) -> dict[str, Any]:
        encoded_latents, availability = self.encode_modalities(batch)
        if allow_completion:
            fused_latents = self.complete_modalities(encoded_latents, availability)
        else:
            if not all(availability.values()):
                raise ValueError("Complete modalities are required when completion is disabled")
            fused_latents = encoded_latents

        logits = self.classifier(self.fuse_latents(fused_latents))
        return {
            "logits": logits,
            "encoded_latents": encoded_latents,
            "fused_latents": fused_latents,
            "availability": availability,
        }

    def completion_consistency_loss(self, latents: dict[str, torch.Tensor]) -> torch.Tensor:
        losses: list[torch.Tensor] = []
        for source in self.modalities:
            for target in self.modalities:
                if source == target:
                    continue
                predicted = self.generators[self.generator_key(source, target)](latents[source])
                losses.append(F.mse_loss(predicted, latents[target]))

        if not losses:
            device = next(self.parameters()).device
            return torch.zeros((), device=device)
        return torch.stack(losses).mean()

    def sample_calibrated_latents(
        self,
        modality: str,
        num_samples: int,
        device: torch.device,
    ) -> torch.Tensor:
        base = torch.randn(num_samples, self.latent_dim, device=device)
        return self.calibrators[modality](base)