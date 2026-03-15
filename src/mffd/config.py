from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class RuntimeConfig:
    device: str = "auto"
    output_dir: str = "outputs"


@dataclass(slots=True)
class ModelConfig:
    latent_dim: int = 64
    encoder_hidden_dims: list[int] = field(default_factory=lambda: [256, 128])
    generator_hidden_dims: list[int] = field(default_factory=lambda: [128, 128])
    fusion_hidden_dims: list[int] = field(default_factory=lambda: [128])
    dropout: float = 0.1
    num_classes: int = 4


@dataclass(slots=True)
class FederatedConfig:
    rounds: int = 5
    local_epochs: int = 2
    batch_size: int = 32
    client_lr: float = 1e-3
    server_lr: float = 5e-3
    weight_decay: float = 1e-4
    lambda_reg: float = 1e-3
    delta_align: float = 5e-2
    alpha_completion: float = 5e-1
    alignment_steps: int = 12
    alignment_samples: int = 128
    covariance_eps: float = 1e-4


@dataclass(slots=True)
class SyntheticDataConfig:
    num_clients: int = 8
    samples_per_client: int = 240
    num_classes: int = 4
    full_client_ratio: float = 0.5
    domain_shift_scale: float = 0.8
    noise_scale: float = 0.35


@dataclass(slots=True)
class DataConfig:
    processed_root: str = "data/processed/clients"
    use_synthetic: bool = True
    synthetic: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)


@dataclass(slots=True)
class ExperimentConfig:
    seed: int = 42
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    modalities: dict[str, int] = field(
        default_factory=lambda: {"vibration": 256, "current": 256}
    )
    model: ModelConfig = field(default_factory=ModelConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    data: DataConfig = field(default_factory=DataConfig)

    @property
    def modality_names(self) -> list[str]:
        return list(self.modalities.keys())


def _merge_dataclass(instance: Any, values: dict[str, Any] | None) -> Any:
    if not values:
        return instance

    for key, value in values.items():
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _merge_dataclass(current, value)
            continue
        setattr(instance, key, value)
    return instance


def build_config(raw: dict[str, Any] | None) -> ExperimentConfig:
    config = ExperimentConfig()
    if not raw:
        return config

    _merge_dataclass(config.runtime, raw.get("runtime"))
    _merge_dataclass(config.model, raw.get("model"))
    _merge_dataclass(config.federated, raw.get("federated"))
    data_values = raw.get("data") or {}
    synthetic_values = data_values.pop("synthetic", None)
    _merge_dataclass(config.data, data_values)
    _merge_dataclass(config.data.synthetic, synthetic_values)

    if "seed" in raw:
        config.seed = raw["seed"]
    if "modalities" in raw:
        config.modalities = {str(key): int(value) for key, value in raw["modalities"].items()}

    return config


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return build_config(raw)
