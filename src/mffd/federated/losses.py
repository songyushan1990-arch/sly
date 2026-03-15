from __future__ import annotations

from collections.abc import Iterable

import torch

from .common import ModalityStatistics


def compute_gaussian_statistics(
    features: torch.Tensor,
    covariance_eps: float,
) -> ModalityStatistics:
    num_samples = int(features.size(0))
    mean = features.mean(dim=0)
    centered = features - mean
    denominator = max(num_samples - 1, 1)
    covariance = centered.T @ centered / denominator
    covariance = covariance + covariance_eps * torch.eye(features.size(1), device=features.device)
    return ModalityStatistics(mean=mean, covariance=covariance, num_samples=num_samples)


def gaussian_kl_divergence(
    source: ModalityStatistics,
    target: ModalityStatistics,
) -> torch.Tensor:
    dimension = source.mean.numel()
    target_inverse = torch.linalg.inv(target.covariance)
    trace_term = torch.trace(target_inverse @ source.covariance)
    mean_delta = (target.mean - source.mean).unsqueeze(0)
    mahalanobis = (mean_delta @ target_inverse @ mean_delta.transpose(0, 1)).squeeze()
    _, source_logdet = torch.linalg.slogdet(source.covariance)
    _, target_logdet = torch.linalg.slogdet(target.covariance)
    return 0.5 * (trace_term + mahalanobis - dimension + target_logdet - source_logdet)


def sample_from_gaussian(
    stats: ModalityStatistics,
    num_samples: int,
    device: torch.device,
) -> torch.Tensor:
    mean = stats.mean.to(device)
    covariance = stats.covariance.to(device)
    cholesky = torch.linalg.cholesky(covariance)
    noise = torch.randn(num_samples, mean.numel(), device=device)
    return mean.unsqueeze(0) + noise @ cholesky.transpose(0, 1)


def mmd_rbf(
    source: torch.Tensor,
    target: torch.Tensor,
    bandwidths: Iterable[float] = (0.5, 1.0, 2.0, 4.0),
) -> torch.Tensor:
    source_distance = torch.cdist(source, source).pow(2)
    target_distance = torch.cdist(target, target).pow(2)
    cross_distance = torch.cdist(source, target).pow(2)

    kernel_xx = 0.0
    kernel_yy = 0.0
    kernel_xy = 0.0
    for bandwidth in bandwidths:
        gamma = 1.0 / (2.0 * bandwidth * bandwidth)
        kernel_xx = kernel_xx + torch.exp(-gamma * source_distance)
        kernel_yy = kernel_yy + torch.exp(-gamma * target_distance)
        kernel_xy = kernel_xy + torch.exp(-gamma * cross_distance)

    return kernel_xx.mean() + kernel_yy.mean() - 2.0 * kernel_xy.mean()


def param_l2_penalty(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    reference_parameters: dict[str, torch.Tensor],
) -> torch.Tensor:
    penalties: list[torch.Tensor] = []
    for name, parameter in named_parameters:
        penalties.append(torch.sum((parameter - reference_parameters[name]) ** 2))
    if not penalties:
        return torch.zeros(())
    return torch.stack(penalties).sum()
