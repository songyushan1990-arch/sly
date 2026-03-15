from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mffd.experiments.benchmark import run_benchmark
from mffd.experiments.config import build_benchmark_config
from mffd.utils import select_device


class Chapter4BenchmarkSmokeTest(unittest.TestCase):
    def test_benchmark_runner_returns_method_summary(self) -> None:
        config = build_benchmark_config(
            {
                "seed": 11,
                "repeats": 1,
                "baselines": ["local_only", "fedmcpa"],
                "runtime": {"device": "cpu", "output_dir": "outputs/test_benchmark"},
                "modalities": {"vibration": 64, "current": 64},
                "data": {
                    "source": "synthetic",
                    "dataset_name": "synthetic_smoke",
                    "train_ratio": 0.8,
                    "dirichlet_alpha": 0.5,
                    "num_classes": 3,
                    "synthetic_total_samples": 120,
                    "noise_scale": 0.1,
                    "domain_shift_scale": 0.05,
                },
                "nodes": [
                    {"client_id": "node1", "modalities": ["vibration", "current"]},
                    {"client_id": "node2", "modalities": ["vibration", "current"]},
                    {"client_id": "node3", "modalities": ["vibration"]},
                    {"client_id": "node4", "modalities": ["current"]},
                ],
                "model": {
                    "encoder_channels": [8, 16, 32],
                    "encoder_kernel_sizes": [7, 5, 3],
                    "latent_dim": 32,
                    "generator_hidden_dims": [32, 32],
                    "fusion_dim": 32,
                    "dropout": 0.0,
                    "num_classes": 3,
                },
                "training": {
                    "rounds": 1,
                    "local_epochs": 1,
                    "finetune_epochs": 1,
                    "batch_size": 8,
                    "optimizer": "sgd",
                    "client_lr": 0.01,
                    "server_lr": 0.001,
                    "momentum": 0.0,
                    "weight_decay": 0.0,
                    "lambda_reg": 0.1,
                    "delta_align": 0.2,
                    "alpha_completion": 0.05,
                    "prox_mu": 0.01,
                    "alignment_steps": 1,
                    "alignment_samples": 8,
                    "covariance_eps": 0.0001,
                },
            }
        )

        result = run_benchmark(config, ROOT, select_device("cpu"))

        self.assertIn("methods", result)
        self.assertIn("local_only", result["methods"])
        self.assertIn("fedmcpa", result["methods"])
        self.assertIn("summary", result["methods"]["fedmcpa"])
        self.assertIn("overall_accuracy", result["methods"]["fedmcpa"]["summary"])


if __name__ == "__main__":
    unittest.main()