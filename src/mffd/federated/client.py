from __future__ import annotations

import copy

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from mffd.config import ExperimentConfig
from mffd.data.datasets import ClientDatasetBundle
from mffd.models import FedMCPAModel

from .common import ClientUpdate, ModalityStatistics
from .losses import compute_gaussian_statistics, gaussian_kl_divergence, param_l2_penalty


def _move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


class FedMCPAClient:
    def __init__(
        self,
        bundle: ClientDatasetBundle,
        config: ExperimentConfig,
        device: torch.device,
    ) -> None:
        self.bundle = bundle
        self.config = config
        self.device = device
        self.personalized_state: dict[str, torch.Tensor] | None = None

    @property
    def client_id(self) -> str:
        return self.bundle.client_id

    @property
    def client_type(self) -> str:
        return self.bundle.client_type

    def _data_loader(self, shuffle: bool) -> DataLoader[dict[str, torch.Tensor]]:
        return DataLoader(
            self.bundle.dataset,
            batch_size=self.config.federated.batch_size,
            shuffle=shuffle,
        )

    def _reference_parameters(self, model: FedMCPAModel) -> dict[str, torch.Tensor]:
        return {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

    def _alignment_loss(
        self,
        encoded_latents: dict[str, torch.Tensor],
        global_references: dict[str, ModalityStatistics],
    ) -> torch.Tensor:
        losses: list[torch.Tensor] = []
        for modality, features in encoded_latents.items():
            reference = global_references.get(modality)
            if reference is None:
                continue
            local_stats = compute_gaussian_statistics(
                features,
                covariance_eps=self.config.federated.covariance_eps,
            )
            target_stats = ModalityStatistics(
                mean=reference.mean.to(features.device),
                covariance=reference.covariance.to(features.device),
                num_samples=reference.num_samples,
            )
            losses.append(gaussian_kl_divergence(local_stats, target_stats))

        if not losses:
            return torch.zeros((), device=self.device)
        return torch.stack(losses).mean()

    def _collect_statistics(self, model: FedMCPAModel) -> dict[str, ModalityStatistics]:
        collected: dict[str, list[torch.Tensor]] = {}
        model.eval()
        with torch.no_grad():
            for raw_batch in self._data_loader(shuffle=False):
                batch = _move_batch_to_device(raw_batch, self.device)
                encoded_latents, _ = model.encode_modalities(batch)
                for modality, features in encoded_latents.items():
                    collected.setdefault(modality, []).append(features.detach())

        statistics: dict[str, ModalityStatistics] = {}
        for modality, chunks in collected.items():
            features = torch.cat(chunks, dim=0)
            statistics[modality] = compute_gaussian_statistics(
                features,
                covariance_eps=self.config.federated.covariance_eps,
            )
        return statistics

    def fit(
        self,
        global_model: FedMCPAModel,
        global_references: dict[str, ModalityStatistics],
    ) -> ClientUpdate:
        local_model = copy.deepcopy(global_model).to(self.device)
        optimizer = Adam(
            local_model.parameters(),
            lr=self.config.federated.client_lr,
            weight_decay=self.config.federated.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        reference_parameters = self._reference_parameters(global_model)

        total_loss = 0.0
        total_correct = 0.0
        total_examples = 0

        for _ in range(self.config.federated.local_epochs):
            local_model.train()
            for raw_batch in self._data_loader(shuffle=True):
                batch = _move_batch_to_device(raw_batch, self.device)
                optimizer.zero_grad()

                labels = batch["label"]
                if self.client_type == "full":
                    outputs = local_model(batch, allow_completion=False)
                    task_loss = criterion(outputs["logits"], labels)
                    completion_loss = local_model.completion_consistency_loss(outputs["encoded_latents"])
                    regularization = param_l2_penalty(local_model.named_parameters(), reference_parameters)
                    loss = (
                        task_loss
                        + self.config.federated.alpha_completion * completion_loss
                        + self.config.federated.lambda_reg * regularization
                    )
                else:
                    outputs = local_model(batch, allow_completion=True)
                    task_loss = criterion(outputs["logits"], labels)
                    alignment_loss = self._alignment_loss(outputs["encoded_latents"], global_references)
                    loss = task_loss + self.config.federated.delta_align * alignment_loss

                loss.backward()
                optimizer.step()

                predictions = outputs["logits"].argmax(dim=1)
                batch_size = int(labels.size(0))
                total_loss += float(loss.detach().cpu()) * batch_size
                total_correct += float((predictions == labels).float().sum().detach().cpu())
                total_examples += batch_size

        statistics = self._collect_statistics(local_model)
        self.personalized_state = {
            key: value.detach().cpu().clone()
            for key, value in local_model.state_dict().items()
        }

        metrics = {
            "loss": total_loss / max(total_examples, 1),
            "accuracy": total_correct / max(total_examples, 1),
        }

        model_state = None
        if self.client_type == "full":
            model_state = {
                key: value.detach().cpu().clone()
                for key, value in local_model.state_dict().items()
            }

        return ClientUpdate(
            client_id=self.client_id,
            client_type=self.client_type,
            num_samples=self.bundle.num_samples,
            stats=statistics,
            metrics=metrics,
            model_state=model_state,
        )
