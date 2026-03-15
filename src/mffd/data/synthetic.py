from __future__ import annotations

from typing import Iterable

import numpy as np

from mffd.config import ExperimentConfig

from .datasets import ClientDatasetBundle, _build_dataset_bundle


def _shared_projection_bank(
    rng: np.random.Generator,
    modalities: dict[str, int],
    shared_dim: int,
) -> dict[str, np.ndarray]:
    return {
        modality: rng.normal(0.0, 1.0 / np.sqrt(shared_dim), size=(shared_dim, input_dim)).astype(np.float32)
        for modality, input_dim in modalities.items()
    }


def _sample_availability(
    modality_names: Iterable[str],
    client_index: int,
    full_client_count: int,
) -> dict[str, bool]:
    names = list(modality_names)
    if client_index < full_client_count:
        return {name: True for name in names}

    missing_modality = names[client_index % len(names)]
    return {name: name != missing_modality for name in names}


def build_synthetic_client_datasets(config: ExperimentConfig) -> list[ClientDatasetBundle]:
    synthetic = config.data.synthetic
    modalities = config.modalities
    modality_names = list(modalities.keys())
    rng = np.random.default_rng(config.seed)

    shared_dim = max(16, config.model.latent_dim)
    class_anchors = rng.normal(
        0.0,
        1.0,
        size=(synthetic.num_classes, shared_dim),
    ).astype(np.float32)
    projections = _shared_projection_bank(rng, modalities, shared_dim)

    full_client_count = max(1, int(round(synthetic.num_clients * synthetic.full_client_ratio)))
    bundles: list[ClientDatasetBundle] = []

    for client_index in range(synthetic.num_clients):
        labels = rng.integers(
            low=0,
            high=synthetic.num_classes,
            size=synthetic.samples_per_client,
            dtype=np.int64,
        )
        availability = _sample_availability(modality_names, client_index, full_client_count)
        client_shift = rng.normal(
            0.0,
            synthetic.domain_shift_scale,
            size=(1, shared_dim),
        ).astype(np.float32)
        shared_features = (
            class_anchors[labels]
            + client_shift
            + rng.normal(
                0.0,
                synthetic.noise_scale,
                size=(synthetic.samples_per_client, shared_dim),
            ).astype(np.float32)
        )

        modality_arrays: dict[str, np.ndarray] = {}
        for modality, input_dim in modalities.items():
            signal = shared_features @ projections[modality]
            noise = rng.normal(
                0.0,
                synthetic.noise_scale,
                size=(synthetic.samples_per_client, input_dim),
            ).astype(np.float32)
            array = signal + noise
            if not availability[modality]:
                array = np.zeros_like(array)
            modality_arrays[modality] = array.astype(np.float32)

        bundles.append(
            _build_dataset_bundle(
                client_id=f"client_{client_index + 1:03d}",
                labels=labels,
                modality_arrays=modality_arrays,
                availability=availability,
            )
        )

    return bundles
