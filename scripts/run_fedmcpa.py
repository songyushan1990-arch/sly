from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mffd.config import load_config
from mffd.data import build_synthetic_client_datasets, load_client_datasets
from mffd.federated import FedMCPAClient, FedMCPAServer
from mffd.models import FedMCPAModel
from mffd.training import FederatedSimulation
from mffd.utils import ensure_directory, select_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FedMCPA federated simulation")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "fedmcpa_default.yaml",
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def build_clients(config, device):
    if config.data.use_synthetic:
        bundles = build_synthetic_client_datasets(config)
    else:
        bundles = load_client_datasets(PROJECT_ROOT / config.data.processed_root, config.modalities)
    return [FedMCPAClient(bundle, config, device) for bundle in bundles]


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if config.data.use_synthetic and config.model.num_classes != config.data.synthetic.num_classes:
        raise ValueError("model.num_classes must match data.synthetic.num_classes when synthetic data is enabled")

    set_seed(config.seed)
    device = select_device(config.runtime.device)
    clients = build_clients(config, device)

    model = FedMCPAModel(config)
    server = FedMCPAServer(model, config, device)
    simulation = FederatedSimulation(server, clients, config)
    result = simulation.run()

    output_dir = ensure_directory(PROJECT_ROOT / config.runtime.output_dir)
    summary = {
        "history": result.history,
        "clients": result.personalized_clients,
        "device": str(device),
        "modalities": config.modality_names,
    }
    with (output_dir / "last_run.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    torch.save(server.global_model.state_dict(), output_dir / "global_model.pt")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
