from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class BenchmarkRuntimeConfig:
    device: str = "auto"
    output_dir: str = "outputs/benchmark"


@dataclass(slots=True)
class BenchmarkDataConfig:
    source: str = "synthetic"
    dataset_name: str = "synthetic_bearing_benchmark"
    centralized_npz: str = ""
    sampling_frequency_khz: float = 12.0
    train_ratio: float = 0.8
    dirichlet_alpha: float = 0.5
    num_classes: int = 4
    synthetic_total_samples: int = 3600
    noise_scale: float = 0.2
    domain_shift_scale: float = 0.15


@dataclass(slots=True)
class BenchmarkModelConfig:
    encoder_channels: list[int] = field(default_factory=lambda: [32, 64, 128])
    encoder_kernel_sizes: list[int] = field(default_factory=lambda: [64, 32, 16])
    latent_dim: int = 128
    generator_hidden_dims: list[int] = field(default_factory=lambda: [256, 128, 128])
    fusion_dim: int = 128
    dropout: float = 0.1
    num_classes: int = 4


@dataclass(slots=True)
class BenchmarkTrainingConfig:
    rounds: int = 100
    local_epochs: int = 2
    finetune_epochs: int = 2
    batch_size: int = 64
    optimizer: str = "sgd"
    client_lr: float = 0.01
    server_lr: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lambda_reg: float = 0.1
    delta_align: float = 0.5
    alpha_completion: float = 0.1
    prox_mu: float = 0.01
    alignment_steps: int = 5
    alignment_samples: int = 128
    covariance_eps: float = 1e-4


@dataclass(slots=True)
class NodeSpec:
    client_id: str
    modalities: list[str]


def default_node_specs() -> list[NodeSpec]:
    return [
        NodeSpec(client_id="node1", modalities=["vibration", "current"]),
        NodeSpec(client_id="node2", modalities=["vibration", "current"]),
        NodeSpec(client_id="node3", modalities=["vibration", "current"]),
        NodeSpec(client_id="node4", modalities=["vibration"]),
        NodeSpec(client_id="node5", modalities=["current"]),
        NodeSpec(client_id="node6", modalities=["current"]),
    ]


@dataclass(slots=True)
class BenchmarkExperimentConfig:
    seed: int = 42
    repeats: int = 3
    baselines: list[str] = field(
        default_factory=lambda: [
            "local_only",
            "zero_imputation_fedavg",
            "fedavg",
            "fedprox",
            "fedavg_ft",
            "fedmcpa",
        ]
    )
    runtime: BenchmarkRuntimeConfig = field(default_factory=BenchmarkRuntimeConfig)
    modalities: dict[str, int] = field(
        default_factory=lambda: {"vibration": 2048, "current": 2048}
    )
    data: BenchmarkDataConfig = field(default_factory=BenchmarkDataConfig)
    model: BenchmarkModelConfig = field(default_factory=BenchmarkModelConfig)
    training: BenchmarkTrainingConfig = field(default_factory=BenchmarkTrainingConfig)
    nodes: list[NodeSpec] = field(default_factory=default_node_specs)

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


def _build_nodes(raw_nodes: list[dict[str, Any]] | None) -> list[NodeSpec]:
    if not raw_nodes:
        return default_node_specs()
    return [
        NodeSpec(
            client_id=str(node["client_id"]),
            modalities=[str(modality) for modality in node["modalities"]],
        )
        for node in raw_nodes
    ]


def build_benchmark_config(raw: dict[str, Any] | None) -> BenchmarkExperimentConfig:
    config = BenchmarkExperimentConfig()
    if not raw:
        return config

    _merge_dataclass(config.runtime, raw.get("runtime"))
    _merge_dataclass(config.data, raw.get("data"))
    _merge_dataclass(config.model, raw.get("model"))
    _merge_dataclass(config.training, raw.get("training"))

    if "seed" in raw:
        config.seed = int(raw["seed"])
    if "repeats" in raw:
        config.repeats = int(raw["repeats"])
    if "baselines" in raw:
        config.baselines = [str(item) for item in raw["baselines"]]
    if "modalities" in raw:
        config.modalities = {str(key): int(value) for key, value in raw["modalities"].items()}
    if "nodes" in raw:
        config.nodes = _build_nodes(raw["nodes"])

    return config


def load_benchmark_config(path: str | Path) -> BenchmarkExperimentConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return build_benchmark_config(raw)
