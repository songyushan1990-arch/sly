from __future__ import annotations

from collections import defaultdict

import torch
from torch.optim import Adam

from mffd.config import ExperimentConfig
from mffd.models import FedMCPAModel

from .common import ClientUpdate, ModalityStatistics
from .losses import mmd_rbf, sample_from_gaussian


def _average_state_dict(
    updates: list[ClientUpdate],
) -> dict[str, torch.Tensor]:
    total_weight = float(sum(update.num_samples for update in updates))
    if total_weight == 0:
        raise ValueError("At least one full-modality update is required for aggregation")

    first_state = updates[0].model_state
    if first_state is None:
        raise ValueError("Missing model state for a full-modality client update")

    aggregated = {
        key: torch.zeros_like(value)
        for key, value in first_state.items()
    }
    for update in updates:
        if update.model_state is None:
            continue
        weight = update.num_samples / total_weight
        for key, value in update.model_state.items():
            aggregated[key] = aggregated[key] + value * weight
    return aggregated


class FedMCPAServer:
    def __init__(
        self,
        global_model: FedMCPAModel,
        config: ExperimentConfig,
        device: torch.device,
    ) -> None:
        self.global_model = global_model.to(device)
        self.config = config
        self.device = device
        self.global_references = self._initialize_references()

    def _initialize_references(self) -> dict[str, ModalityStatistics]:
        references: dict[str, ModalityStatistics] = {}
        latent_dim = self.config.model.latent_dim
        eye = torch.eye(latent_dim, device=self.device)
        for modality in self.config.modality_names:
            references[modality] = ModalityStatistics(
                mean=torch.zeros(latent_dim, device=self.device),
                covariance=eye.clone(),
                num_samples=0,
            )
        return references

    def _aggregate_statistics(
        self,
        updates: list[ClientUpdate],
    ) -> dict[str, ModalityStatistics]:
        grouped: dict[str, list[ModalityStatistics]] = defaultdict(list)
        for update in updates:
            for modality, stats in update.stats.items():
                grouped[modality].append(stats)

        aggregated: dict[str, ModalityStatistics] = {}
        eye = torch.eye(self.config.model.latent_dim, device=self.device)
        for modality in self.config.modality_names:
            if modality not in grouped:
                aggregated[modality] = self.global_references[modality]
                continue

            means = torch.stack([stats.mean.to(self.device) for stats in grouped[modality]], dim=0)
            covariances = torch.stack(
                [stats.covariance.to(self.device) for stats in grouped[modality]],
                dim=0,
            )
            aggregated[modality] = ModalityStatistics(
                mean=means.mean(dim=0),
                covariance=covariances.mean(dim=0)
                + self.config.federated.covariance_eps * eye,
                num_samples=sum(stats.num_samples for stats in grouped[modality]),
            )
        return aggregated

    def _distribution_correction(self) -> float:
        optimizer = Adam(
            self.global_model.calibrators.parameters(),
            lr=self.config.federated.server_lr,
        )
        final_loss = 0.0
        for _ in range(self.config.federated.alignment_steps):
            optimizer.zero_grad()
            losses: list[torch.Tensor] = []
            for modality, reference in self.global_references.items():
                if reference.num_samples == 0:
                    continue
                current_samples = self.global_model.sample_calibrated_latents(
                    modality=modality,
                    num_samples=self.config.federated.alignment_samples,
                    device=self.device,
                )
                target_samples = sample_from_gaussian(
                    reference,
                    num_samples=self.config.federated.alignment_samples,
                    device=self.device,
                )
                losses.append(mmd_rbf(current_samples, target_samples))

            if not losses:
                break

            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().cpu())
        return final_loss

    def aggregate(self, updates: list[ClientUpdate]) -> dict[str, float]:
        full_updates = [update for update in updates if update.model_state is not None]
        if full_updates:
            averaged_state = _average_state_dict(full_updates)
            self.global_model.load_state_dict(averaged_state, strict=True)

        self.global_references = self._aggregate_statistics(updates)
        alignment_loss = self._distribution_correction()

        return {
            "alignment_loss": alignment_loss,
            "num_full_clients": float(len(full_updates)),
            "num_missing_clients": float(len(updates) - len(full_updates)),
        }
