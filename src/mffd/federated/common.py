from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(slots=True)
class ModalityStatistics:
    mean: torch.Tensor
    covariance: torch.Tensor
    num_samples: int


@dataclass(slots=True)
class ClientUpdate:
    client_id: str
    client_type: str
    num_samples: int
    stats: dict[str, ModalityStatistics]
    metrics: dict[str, float]
    model_state: dict[str, torch.Tensor] | None = None
