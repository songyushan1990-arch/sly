from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mffd.config import build_config
from mffd.data import build_synthetic_client_datasets
from mffd.federated import FedMCPAClient, FedMCPAServer
from mffd.models import FedMCPAModel
from mffd.training import FederatedSimulation
from mffd.utils import select_device, set_seed


class FedMCPASmokeTest(unittest.TestCase):
    def test_single_round_simulation_runs(self) -> None:
        config = build_config(
            {
                "seed": 7,
                "runtime": {"device": "cpu", "output_dir": "outputs"},
                "modalities": {"vibration": 12, "current": 10},
                "model": {
                    "latent_dim": 8,
                    "encoder_hidden_dims": [16],
                    "generator_hidden_dims": [16],
                    "fusion_hidden_dims": [12],
                    "dropout": 0.0,
                    "num_classes": 3,
                },
                "federated": {
                    "rounds": 1,
                    "local_epochs": 1,
                    "batch_size": 8,
                    "client_lr": 0.001,
                    "server_lr": 0.01,
                    "weight_decay": 0.0,
                    "lambda_reg": 0.001,
                    "delta_align": 0.05,
                    "alpha_completion": 0.2,
                    "alignment_steps": 2,
                    "alignment_samples": 12,
                    "covariance_eps": 0.0001,
                },
                "data": {
                    "use_synthetic": True,
                    "synthetic": {
                        "num_clients": 4,
                        "samples_per_client": 24,
                        "num_classes": 3,
                        "full_client_ratio": 0.5,
                        "domain_shift_scale": 0.3,
                        "noise_scale": 0.2,
                    },
                },
            }
        )

        set_seed(config.seed)
        device = select_device("cpu")
        bundles = build_synthetic_client_datasets(config)
        clients = [FedMCPAClient(bundle, config, device) for bundle in bundles]
        server = FedMCPAServer(FedMCPAModel(config), config, device)

        result = FederatedSimulation(server, clients, config).run()

        self.assertEqual(len(result.history), 1)
        self.assertIn("alignment_loss", result.history[0])
        self.assertTrue(any(client["client_type"] == "missing" for client in result.personalized_clients.values()))


if __name__ == "__main__":
    unittest.main()