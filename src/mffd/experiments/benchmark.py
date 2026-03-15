from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader

from mffd.federated.common import ModalityStatistics
from mffd.federated.losses import (
    compute_gaussian_statistics,
    gaussian_kl_divergence,
    mmd_rbf,
    param_l2_penalty,
    sample_from_gaussian,
)
from mffd.utils import set_seed

from .config import BenchmarkExperimentConfig
from .datasets import ClientSplit, build_benchmark_client_splits, build_client_table
from .metrics import summarize_predictions
from .model import BenchmarkFedMCPAModel


@dataclass(slots=True)
class ClientUpdate:
    client_id: str
    client_type: str
    num_samples: int
    state: dict[str, torch.Tensor]
    metrics: dict[str, float]
    stats: dict[str, ModalityStatistics]


def _clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


def _move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _build_model(
    config: BenchmarkExperimentConfig,
    device: torch.device,
    state: dict[str, torch.Tensor] | None = None,
) -> BenchmarkFedMCPAModel:
    model = BenchmarkFedMCPAModel(config).to(device)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model


def _build_optimizer(
    model: nn.Module,
    config: BenchmarkExperimentConfig,
    learning_rate: float | None = None,
) -> torch.optim.Optimizer:
    lr = config.training.client_lr if learning_rate is None else learning_rate
    if config.training.optimizer.lower() == "sgd":
        return SGD(
            model.parameters(),
            lr=lr,
            momentum=config.training.momentum,
            weight_decay=config.training.weight_decay,
        )
    return Adam(model.parameters(), lr=lr, weight_decay=config.training.weight_decay)


def _data_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader[dict[str, torch.Tensor]]:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _alignment_loss(
    encoded_latents: dict[str, torch.Tensor],
    global_references: dict[str, ModalityStatistics],
    config: BenchmarkExperimentConfig,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for modality, features in encoded_latents.items():
        reference = global_references.get(modality)
        if reference is None or reference.num_samples == 0:
            continue
        local_stats = compute_gaussian_statistics(features, config.training.covariance_eps)
        target_stats = ModalityStatistics(
            mean=reference.mean.to(features.device),
            covariance=reference.covariance.to(features.device),
            num_samples=reference.num_samples,
        )
        losses.append(gaussian_kl_divergence(local_stats, target_stats))

    if not losses:
        device = next(iter(encoded_latents.values())).device if encoded_latents else torch.device("cpu")
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def _collect_statistics(
    model: BenchmarkFedMCPAModel,
    dataset,
    config: BenchmarkExperimentConfig,
    device: torch.device,
) -> dict[str, ModalityStatistics]:
    model.eval()
    collected: dict[str, list[torch.Tensor]] = {}
    with torch.no_grad():
        for raw_batch in _data_loader(dataset, config.training.batch_size, shuffle=False):
            batch = _move_batch_to_device(raw_batch, device)
            encoded_latents, _ = model.encode_modalities(batch)
            for modality, features in encoded_latents.items():
                collected.setdefault(modality, []).append(features.detach())

    output: dict[str, ModalityStatistics] = {}
    for modality, chunks in collected.items():
        output[modality] = compute_gaussian_statistics(
            torch.cat(chunks, dim=0),
            config.training.covariance_eps,
        )
    return output


def _train_client(
    initial_state: dict[str, torch.Tensor],
    client_split: ClientSplit,
    config: BenchmarkExperimentConfig,
    device: torch.device,
    epochs: int,
    completion_mode: str,
    regularization_weight: float = 0.0,
    regularization_reference: dict[str, torch.Tensor] | None = None,
    alignment_weight: float = 0.0,
    global_references: dict[str, ModalityStatistics] | None = None,
    completion_weight: float = 0.0,
) -> ClientUpdate:
    model = _build_model(config, device, initial_state)
    optimizer = _build_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()

    reference_parameters = None
    if regularization_reference is not None:
        reference_parameters = {
            name: value.to(device)
            for name, value in regularization_reference.items()
        }

    total_loss = 0.0
    total_correct = 0.0
    total_examples = 0

    model.train()
    for _ in range(epochs):
        for raw_batch in _data_loader(client_split.train_dataset, config.training.batch_size, shuffle=True):
            batch = _move_batch_to_device(raw_batch, device)
            labels = batch["label"]
            optimizer.zero_grad()
            outputs = model(batch, completion_mode=completion_mode)
            loss = criterion(outputs["logits"], labels)

            if completion_weight > 0.0:
                loss = loss + completion_weight * model.completion_consistency_loss(outputs["encoded_latents"])
            if regularization_weight > 0.0 and reference_parameters is not None:
                loss = loss + regularization_weight * param_l2_penalty(model.named_parameters(), reference_parameters)
            if alignment_weight > 0.0 and global_references is not None:
                loss = loss + alignment_weight * _alignment_loss(outputs["encoded_latents"], global_references, config)

            loss.backward()
            optimizer.step()

            predictions = outputs["logits"].argmax(dim=1)
            batch_size = int(labels.size(0))
            total_loss += float(loss.detach().cpu()) * batch_size
            total_correct += float((predictions == labels).float().sum().detach().cpu())
            total_examples += batch_size

    stats = _collect_statistics(model, client_split.train_dataset, config, device)
    return ClientUpdate(
        client_id=client_split.client_id,
        client_type=client_split.client_type,
        num_samples=client_split.num_train,
        state=_clone_state_dict(model.state_dict()),
        metrics={
            "loss": total_loss / max(total_examples, 1),
            "accuracy": total_correct / max(total_examples, 1),
        },
        stats=stats,
    )


def _aggregate_states(updates: list[ClientUpdate]) -> dict[str, torch.Tensor]:
    if not updates:
        raise ValueError("At least one client update is required for aggregation")
    total_weight = float(sum(update.num_samples for update in updates))
    first_state = updates[0].state
    aggregated = {key: torch.zeros_like(value) for key, value in first_state.items()}
    for update in updates:
        weight = update.num_samples / total_weight
        for key, value in update.state.items():
            aggregated[key] = aggregated[key] + value * weight
    return aggregated


def _initialize_global_references(
    config: BenchmarkExperimentConfig,
    device: torch.device,
) -> dict[str, ModalityStatistics]:
    eye = torch.eye(config.model.latent_dim, device=device)
    return {
        modality: ModalityStatistics(
            mean=torch.zeros(config.model.latent_dim, device=device),
            covariance=eye.clone(),
            num_samples=0,
        )
        for modality in config.modality_names
    }


def _aggregate_statistics(
    updates: list[ClientUpdate],
    config: BenchmarkExperimentConfig,
    device: torch.device,
    previous: dict[str, ModalityStatistics],
) -> dict[str, ModalityStatistics]:
    grouped: dict[str, list[ModalityStatistics]] = {modality: [] for modality in config.modality_names}
    for update in updates:
        for modality, stats in update.stats.items():
            grouped[modality].append(stats)

    eye = torch.eye(config.model.latent_dim, device=device)
    aggregated: dict[str, ModalityStatistics] = {}
    for modality in config.modality_names:
        if not grouped[modality]:
            aggregated[modality] = previous[modality]
            continue
        means = torch.stack([stats.mean.to(device) for stats in grouped[modality]], dim=0)
        covariances = torch.stack([stats.covariance.to(device) for stats in grouped[modality]], dim=0)
        aggregated[modality] = ModalityStatistics(
            mean=means.mean(dim=0),
            covariance=covariances.mean(dim=0) + config.training.covariance_eps * eye,
            num_samples=sum(stats.num_samples for stats in grouped[modality]),
        )
    return aggregated


def _distribution_correction(
    global_state: dict[str, torch.Tensor],
    references: dict[str, ModalityStatistics],
    config: BenchmarkExperimentConfig,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], float]:
    model = _build_model(config, device, global_state)
    optimizer = SGD(
        model.calibrators.parameters(),
        lr=config.training.server_lr,
        momentum=config.training.momentum,
    )
    final_loss = 0.0

    for _ in range(config.training.alignment_steps):
        optimizer.zero_grad()
        losses: list[torch.Tensor] = []
        for modality, reference in references.items():
            if reference.num_samples == 0:
                continue
            current_samples = model.sample_calibrated_latents(
                modality,
                config.training.alignment_samples,
                device,
            )
            target_samples = sample_from_gaussian(reference, config.training.alignment_samples, device)
            losses.append(mmd_rbf(current_samples, target_samples))

        if not losses:
            break

        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())

    return _clone_state_dict(model.state_dict()), final_loss


def _evaluate_models(
    client_splits: list[ClientSplit],
    config: BenchmarkExperimentConfig,
    device: torch.device,
    global_state: dict[str, torch.Tensor] | None,
    personalized_states: dict[str, dict[str, torch.Tensor]] | None,
    zero_for_missing: bool,
    use_personalized: bool,
) -> dict[str, float]:
    grouped_true = {"full": [], "missing": [], "overall": []}
    grouped_pred = {"full": [], "missing": [], "overall": []}
    model = _build_model(config, device)

    for client_split in client_splits:
        if use_personalized:
            state = personalized_states[client_split.client_id]
        else:
            state = global_state
        if state is None:
            raise ValueError("A model state must be provided for evaluation")

        model.load_state_dict(state, strict=True)
        model.eval()
        completion_mode = "strict" if client_split.client_type == "full" else ("zero" if zero_for_missing else "generate")

        group_key = "full" if client_split.client_type == "full" else "missing"
        with torch.no_grad():
            for raw_batch in _data_loader(client_split.test_dataset, config.training.batch_size, shuffle=False):
                batch = _move_batch_to_device(raw_batch, device)
                outputs = model(batch, completion_mode=completion_mode)
                predictions = outputs["logits"].argmax(dim=1).detach().cpu().numpy()
                labels = batch["label"].detach().cpu().numpy()

                grouped_true[group_key].extend(labels.tolist())
                grouped_pred[group_key].extend(predictions.tolist())
                grouped_true["overall"].extend(labels.tolist())
                grouped_pred["overall"].extend(predictions.tolist())

    return summarize_predictions(grouped_true, grouped_pred, config.model.num_classes)


def _average_training_metrics(updates: list[ClientUpdate]) -> dict[str, float]:
    if not updates:
        return {"train_loss": 0.0, "train_accuracy": 0.0}
    return {
        "train_loss": float(np.mean([update.metrics["loss"] for update in updates])),
        "train_accuracy": float(np.mean([update.metrics["accuracy"] for update in updates])),
    }


def _run_local_only(
    client_splits: list[ClientSplit],
    config: BenchmarkExperimentConfig,
    device: torch.device,
) -> dict[str, object]:
    base_state = _clone_state_dict(_build_model(config, device).state_dict())
    personalized_states = {client.client_id: deepcopy(base_state) for client in client_splits}
    history: list[dict[str, float]] = []

    for round_index in range(1, config.training.rounds + 1):
        updates: list[ClientUpdate] = []
        for client in client_splits:
            completion_mode = "strict" if client.client_type == "full" else "zero"
            update = _train_client(
                personalized_states[client.client_id],
                client,
                config,
                device,
                epochs=config.training.local_epochs,
                completion_mode=completion_mode,
            )
            personalized_states[client.client_id] = update.state
            updates.append(update)

        evaluation = _evaluate_models(
            client_splits,
            config,
            device,
            global_state=None,
            personalized_states=personalized_states,
            zero_for_missing=True,
            use_personalized=True,
        )
        history.append({"round": float(round_index), **_average_training_metrics(updates), **evaluation})

    return {
        "history": history,
        "metrics": history[-1],
        "personalized_states": personalized_states,
    }


def _run_zero_imputation_fedavg(
    client_splits: list[ClientSplit],
    config: BenchmarkExperimentConfig,
    device: torch.device,
) -> dict[str, object]:
    global_state = _clone_state_dict(_build_model(config, device).state_dict())
    history: list[dict[str, float]] = []

    for round_index in range(1, config.training.rounds + 1):
        updates = [
            _train_client(
                global_state,
                client,
                config,
                device,
                epochs=config.training.local_epochs,
                completion_mode="zero",
            )
            for client in client_splits
        ]
        global_state = _aggregate_states(updates)
        evaluation = _evaluate_models(
            client_splits,
            config,
            device,
            global_state=global_state,
            personalized_states=None,
            zero_for_missing=True,
            use_personalized=False,
        )
        history.append({"round": float(round_index), **_average_training_metrics(updates), **evaluation})

    return {"history": history, "metrics": history[-1], "global_state": global_state}


def _run_fedavg_family(
    client_splits: list[ClientSplit],
    config: BenchmarkExperimentConfig,
    device: torch.device,
    method: str,
) -> dict[str, object]:
    global_state = _clone_state_dict(_build_model(config, device).state_dict())
    full_clients = [client for client in client_splits if client.client_type == "full"]
    history: list[dict[str, float]] = []

    for round_index in range(1, config.training.rounds + 1):
        updates = [
            _train_client(
                global_state,
                client,
                config,
                device,
                epochs=config.training.local_epochs,
                completion_mode="strict",
                regularization_weight=config.training.prox_mu if method == "fedprox" else 0.0,
                regularization_reference=global_state if method == "fedprox" else None,
                completion_weight=config.training.alpha_completion,
            )
            for client in full_clients
        ]
        global_state = _aggregate_states(updates)
        evaluation = _evaluate_models(
            client_splits,
            config,
            device,
            global_state=global_state,
            personalized_states=None,
            zero_for_missing=False,
            use_personalized=False,
        )
        history.append({"round": float(round_index), **_average_training_metrics(updates), **evaluation})

    if method != "fedavg_ft":
        return {"history": history, "metrics": history[-1], "global_state": global_state}

    personalized_states: dict[str, dict[str, torch.Tensor]] = {}
    finetune_updates: list[ClientUpdate] = []
    for client in client_splits:
        completion_mode = "strict" if client.client_type == "full" else "generate"
        update = _train_client(
            global_state,
            client,
            config,
            device,
            epochs=config.training.finetune_epochs,
            completion_mode=completion_mode,
            completion_weight=config.training.alpha_completion if client.client_type == "full" else 0.0,
        )
        personalized_states[client.client_id] = update.state
        finetune_updates.append(update)

    finetune_metrics = _evaluate_models(
        client_splits,
        config,
        device,
        global_state=None,
        personalized_states=personalized_states,
        zero_for_missing=False,
        use_personalized=True,
    )
    history.append(
        {
            "round": float(config.training.rounds + 1),
            "finetuned": 1.0,
            **_average_training_metrics(finetune_updates),
            **finetune_metrics,
        }
    )
    return {
        "history": history,
        "metrics": history[-1],
        "global_state": global_state,
        "personalized_states": personalized_states,
    }


def _run_fedmcpa(
    client_splits: list[ClientSplit],
    config: BenchmarkExperimentConfig,
    device: torch.device,
) -> dict[str, object]:
    global_state = _clone_state_dict(_build_model(config, device).state_dict())
    global_references = _initialize_global_references(config, device)
    personalized_states = {client.client_id: deepcopy(global_state) for client in client_splits}
    history: list[dict[str, float]] = []

    for round_index in range(1, config.training.rounds + 1):
        updates: list[ClientUpdate] = []
        full_updates: list[ClientUpdate] = []
        for client in client_splits:
            if client.client_type == "full":
                update = _train_client(
                    global_state,
                    client,
                    config,
                    device,
                    epochs=config.training.local_epochs,
                    completion_mode="strict",
                    regularization_weight=config.training.lambda_reg,
                    regularization_reference=global_state,
                    completion_weight=config.training.alpha_completion,
                )
                full_updates.append(update)
            else:
                update = _train_client(
                    global_state,
                    client,
                    config,
                    device,
                    epochs=config.training.local_epochs,
                    completion_mode="generate",
                    alignment_weight=config.training.delta_align,
                    global_references=global_references,
                )
            personalized_states[client.client_id] = update.state
            updates.append(update)

        if full_updates:
            global_state = _aggregate_states(full_updates)
        global_references = _aggregate_statistics(updates, config, device, global_references)
        global_state, alignment_loss = _distribution_correction(global_state, global_references, config, device)

        evaluation = _evaluate_models(
            client_splits,
            config,
            device,
            global_state=None,
            personalized_states=personalized_states,
            zero_for_missing=False,
            use_personalized=True,
        )
        history.append(
            {
                "round": float(round_index),
                "alignment_loss": alignment_loss,
                **_average_training_metrics(updates),
                **evaluation,
            }
        )

    return {
        "history": history,
        "metrics": history[-1],
        "global_state": global_state,
        "personalized_states": personalized_states,
    }


def _summarize_repeat_metrics(repeats: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    keys = [
        "full_accuracy",
        "missing_accuracy",
        "overall_accuracy",
        "macro_f1",
    ]
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        values = np.asarray([float(repeat["metrics"][key]) for repeat in repeats], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
        }
    return summary


def _run_single_method(
    method: str,
    client_splits: list[ClientSplit],
    config: BenchmarkExperimentConfig,
    device: torch.device,
) -> dict[str, object]:
    if method == "local_only":
        return _run_local_only(client_splits, config, device)
    if method == "zero_imputation_fedavg":
        return _run_zero_imputation_fedavg(client_splits, config, device)
    if method in {"fedavg", "fedprox", "fedavg_ft"}:
        return _run_fedavg_family(client_splits, config, device, method)
    if method == "fedmcpa":
        return _run_fedmcpa(client_splits, config, device)
    raise ValueError(f"Unsupported benchmark method: {method}")


def run_benchmark(
    config: BenchmarkExperimentConfig,
    project_root: str | Path,
    device: torch.device,
) -> dict[str, object]:
    project_path = Path(project_root)
    method_repeats = {method: [] for method in config.baselines}
    reference_client_table: list[dict[str, object]] | None = None

    for repeat_index in range(config.repeats):
        repeat_seed = config.seed + repeat_index
        client_splits = build_benchmark_client_splits(config, project_path, repeat_seed)
        client_table = build_client_table(client_splits)
        if reference_client_table is None:
            reference_client_table = client_table

        for method in config.baselines:
            set_seed(repeat_seed)
            result = _run_single_method(method, client_splits, config, device)
            method_repeats[method].append(
                {
                    "seed": repeat_seed,
                    "client_table": client_table,
                    "history": result["history"],
                    "metrics": result["metrics"],
                }
            )

    return {
        "dataset": {
            "dataset_name": config.data.dataset_name,
            "sampling_frequency_khz": config.data.sampling_frequency_khz,
            "train_ratio": config.data.train_ratio,
            "dirichlet_alpha": config.data.dirichlet_alpha,
            "num_clients": len(config.nodes),
            "modalities": config.modalities,
        },
        "client_table": reference_client_table or [],
        "methods": {
            method: {
                "summary": _summarize_repeat_metrics(repeats),
                "repeats": repeats,
            }
            for method, repeats in method_repeats.items()
        },
    }