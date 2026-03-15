from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mffd.data.datasets import MultimodalTensorDataset

from .config import BenchmarkExperimentConfig, NodeSpec


@dataclass(slots=True)
class ClientSplit:
    client_id: str
    train_dataset: MultimodalTensorDataset
    test_dataset: MultimodalTensorDataset
    available_modalities: tuple[str, ...]

    @property
    def client_type(self) -> str:
        return "full" if len(self.available_modalities) == len(self.train_dataset.availability) else "missing"

    @property
    def num_train(self) -> int:
        return len(self.train_dataset)

    @property
    def num_test(self) -> int:
        return len(self.test_dataset)


def _build_tensor_dataset(
    modality_arrays: dict[str, np.ndarray],
    labels: np.ndarray,
    availability: dict[str, bool],
) -> MultimodalTensorDataset:
    tensors = {
        modality: torch.from_numpy(array.astype(np.float32))
        for modality, array in modality_arrays.items()
    }
    label_tensor = torch.from_numpy(labels.astype(np.int64))
    return MultimodalTensorDataset(tensors, label_tensor, availability)


def _build_templates(
    modalities: dict[str, int],
    num_classes: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    templates: dict[str, np.ndarray] = {}
    for modality, signal_length in modalities.items():
        time = np.linspace(0.0, 1.0, signal_length, endpoint=False, dtype=np.float32)
        modality_templates = []
        for class_index in range(num_classes):
            base_frequency = 3.0 + class_index * 1.7 + (0.5 if modality == "current" else 0.0)
            phase_a = rng.uniform(0.0, np.pi)
            phase_b = rng.uniform(0.0, np.pi)
            waveform = (
                np.sin(2.0 * np.pi * base_frequency * time + phase_a)
                + 0.45 * np.sin(2.0 * np.pi * base_frequency * 2.3 * time + phase_b)
                + 0.2 * np.cos(2.0 * np.pi * base_frequency * 3.1 * time)
            )
            envelope = 1.0 + 0.1 * (class_index + 1) * np.cos(2.0 * np.pi * time)
            modality_templates.append((waveform * envelope).astype(np.float32))
        templates[modality] = np.stack(modality_templates, axis=0)
    return templates


def _generate_synthetic_centralized_dataset(
    config: BenchmarkExperimentConfig,
    seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    total_samples = config.data.synthetic_total_samples
    labels = rng.integers(0, config.data.num_classes, size=total_samples, dtype=np.int64)
    templates = _build_templates(config.modalities, config.data.num_classes, rng)

    arrays: dict[str, np.ndarray] = {}
    for modality, template_bank in templates.items():
        signal_length = template_bank.shape[1]
        base = template_bank[labels]
        noise = rng.normal(
            0.0,
            config.data.noise_scale,
            size=(total_samples, signal_length),
        ).astype(np.float32)
        arrays[modality] = base + noise
    return arrays, labels


def _load_centralized_npz(
    npz_path: Path,
    modalities: dict[str, int],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    npz = np.load(npz_path, allow_pickle=False)
    if "labels" not in npz.files:
        raise ValueError(f"Missing labels in {npz_path}")

    labels = np.asarray(npz["labels"], dtype=np.int64)
    arrays: dict[str, np.ndarray] = {}
    for modality, signal_length in modalities.items():
        if modality not in npz.files:
            raise ValueError(f"Missing modality {modality} in {npz_path}")
        array = np.asarray(npz[modality], dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != signal_length:
            raise ValueError(
                f"Expected modality {modality} to have shape [N, {signal_length}] in {npz_path}"
            )
        arrays[modality] = array
    return arrays, labels


def _stratified_split(
    labels: np.ndarray,
    train_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    train_indices: list[int] = []
    test_indices: list[int] = []
    for class_index in np.unique(labels):
        class_indices = np.where(labels == class_index)[0]
        rng.shuffle(class_indices)
        split_point = max(1, int(round(len(class_indices) * train_ratio)))
        split_point = min(split_point, len(class_indices) - 1)
        train_indices.extend(class_indices[:split_point].tolist())
        test_indices.extend(class_indices[split_point:].tolist())

    train_array = np.asarray(train_indices, dtype=np.int64)
    test_array = np.asarray(test_indices, dtype=np.int64)
    rng.shuffle(train_array)
    rng.shuffle(test_array)
    return train_array, test_array


def _ensure_non_empty_partitions(
    partitions: list[list[int]],
    rng: np.random.Generator,
) -> list[np.ndarray]:
    empty_clients = [index for index, values in enumerate(partitions) if not values]
    while empty_clients:
        largest_client = max(range(len(partitions)), key=lambda index: len(partitions[index]))
        moved_index = partitions[largest_client].pop(rng.integers(0, len(partitions[largest_client])))
        partitions[empty_clients[0]].append(moved_index)
        empty_clients = [index for index, values in enumerate(partitions) if not values]

    output = [np.asarray(sorted(indices), dtype=np.int64) for indices in partitions]
    return output


def _dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    for _ in range(64):
        partitions: list[list[int]] = [[] for _ in range(num_clients)]
        for class_index in np.unique(labels):
            class_indices = np.where(labels == class_index)[0]
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            cut_points = (np.cumsum(proportions[:-1]) * len(class_indices)).astype(int)
            class_splits = np.split(class_indices, cut_points)
            for client_index, split in enumerate(class_splits):
                partitions[client_index].extend(split.tolist())

        if all(partitions):
            return [np.asarray(sorted(indices), dtype=np.int64) for indices in partitions]

    return _ensure_non_empty_partitions(partitions, rng)


def _apply_client_shift(
    array: np.ndarray,
    rng: np.random.Generator,
    scale: float,
) -> np.ndarray:
    gain = 1.0 + rng.normal(0.0, scale)
    bias = rng.normal(0.0, scale * 0.2)
    return (array * gain + bias).astype(np.float32)


def _subset_modalities(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    node: NodeSpec,
    config: BenchmarkExperimentConfig,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    modality_arrays: dict[str, np.ndarray] = {}
    availability = {modality: modality in node.modalities for modality in config.modality_names}
    for modality, signal_length in config.modalities.items():
        subset = arrays[modality][indices].copy()
        if availability[modality]:
            subset = _apply_client_shift(subset, rng, config.data.domain_shift_scale)
        else:
            subset = np.zeros((len(indices), signal_length), dtype=np.float32)
        modality_arrays[modality] = subset.astype(np.float32)
    return modality_arrays, availability


def build_client_table(client_splits: list[ClientSplit]) -> list[dict[str, object]]:
    return [
        {
            "client_id": client.client_id,
            "client_type": client.client_type,
            "available_modalities": list(client.available_modalities),
            "num_train": client.num_train,
            "num_test": client.num_test,
        }
        for client in client_splits
    ]


def build_benchmark_client_splits(
    config: BenchmarkExperimentConfig,
    project_root: Path,
    seed: int,
) -> list[ClientSplit]:
    rng = np.random.default_rng(seed)
    if config.data.source == "npz":
        if not config.data.centralized_npz:
            raise ValueError("data.centralized_npz must be set when data.source=npz")
        arrays, labels = _load_centralized_npz(project_root / config.data.centralized_npz, config.modalities)
    else:
        arrays, labels = _generate_synthetic_centralized_dataset(config, seed)

    train_indices, test_indices = _stratified_split(labels, config.data.train_ratio, rng)
    train_labels = labels[train_indices]
    test_labels = labels[test_indices]

    train_partitions = _dirichlet_partition(train_labels, len(config.nodes), config.data.dirichlet_alpha, rng)
    test_partitions = _dirichlet_partition(test_labels, len(config.nodes), config.data.dirichlet_alpha, rng)

    client_splits: list[ClientSplit] = []
    for node_index, node in enumerate(config.nodes):
        local_rng = np.random.default_rng(seed * 997 + node_index)
        local_train_indices = train_indices[train_partitions[node_index]]
        local_test_indices = test_indices[test_partitions[node_index]]

        train_arrays, availability = _subset_modalities(arrays, local_train_indices, node, config, local_rng)
        test_arrays, _ = _subset_modalities(arrays, local_test_indices, node, config, local_rng)

        train_dataset = _build_tensor_dataset(train_arrays, labels[local_train_indices], availability)
        test_dataset = _build_tensor_dataset(test_arrays, labels[local_test_indices], availability)
        client_splits.append(
            ClientSplit(
                client_id=node.client_id,
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                available_modalities=tuple(node.modalities),
            )
        )

    return client_splits
