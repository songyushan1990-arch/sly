from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MultimodalTensorDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        modalities: dict[str, torch.Tensor],
        labels: torch.Tensor,
        availability: dict[str, bool],
    ) -> None:
        self.modalities = modalities
        self.labels = labels.long()
        self.availability = availability

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {name: tensor[index] for name, tensor in self.modalities.items()}
        item["label"] = self.labels[index]
        for modality, available in self.availability.items():
            item[f"mask_{modality}"] = torch.tensor(float(available), dtype=torch.float32)
        return item


@dataclass(slots=True)
class ClientDatasetBundle:
    client_id: str
    dataset: MultimodalTensorDataset
    available_modalities: tuple[str, ...]

    @property
    def num_samples(self) -> int:
        return len(self.dataset)

    @property
    def client_type(self) -> str:
        return "full" if all(self.dataset.availability.values()) else "missing"


def _load_mask(npz: np.lib.npyio.NpzFile, key: str) -> bool | None:
    if key not in npz.files:
        return None
    raw = np.asarray(npz[key]).reshape(-1)
    if raw.size == 0:
        return None
    return bool(raw[0])


def _build_dataset_bundle(
    client_id: str,
    labels: np.ndarray,
    modality_arrays: dict[str, np.ndarray],
    availability: dict[str, bool],
) -> ClientDatasetBundle:
    tensors = {
        modality: torch.from_numpy(array.astype(np.float32))
        for modality, array in modality_arrays.items()
    }
    label_tensor = torch.from_numpy(labels.astype(np.int64))
    dataset = MultimodalTensorDataset(tensors, label_tensor, availability)
    available_modalities = tuple(
        modality for modality, is_available in availability.items() if is_available
    )
    return ClientDatasetBundle(
        client_id=client_id,
        dataset=dataset,
        available_modalities=available_modalities,
    )


def load_client_datasets(
    root: str | Path,
    modality_dims: dict[str, int],
) -> list[ClientDatasetBundle]:
    root_path = Path(root)
    bundles: list[ClientDatasetBundle] = []
    for client_dir in sorted(path for path in root_path.iterdir() if path.is_dir()):
        train_path = client_dir / "train.npz"
        if not train_path.exists():
            continue

        npz = np.load(train_path, allow_pickle=False)
        if "labels" not in npz.files:
            raise ValueError(f"Missing labels in {train_path}")

        labels = np.asarray(npz["labels"], dtype=np.int64)
        num_samples = int(labels.shape[0])
        modality_arrays: dict[str, np.ndarray] = {}
        availability: dict[str, bool] = {}

        for modality, input_dim in modality_dims.items():
            mask_key = f"mask_{modality}"
            is_available = _load_mask(npz, mask_key)
            has_modality = modality in npz.files

            if is_available is None:
                is_available = has_modality

            if has_modality and is_available:
                array = np.asarray(npz[modality], dtype=np.float32)
            else:
                array = np.zeros((num_samples, input_dim), dtype=np.float32)

            if array.shape[0] != num_samples:
                raise ValueError(f"Inconsistent sample count in {train_path} for modality {modality}")

            modality_arrays[modality] = array
            availability[modality] = bool(is_available)

        bundles.append(
            _build_dataset_bundle(
                client_id=client_dir.name,
                labels=labels,
                modality_arrays=modality_arrays,
                availability=availability,
            )
        )

    if not bundles:
        raise FileNotFoundError(f"No client datasets were found under {root_path}")
    return bundles
