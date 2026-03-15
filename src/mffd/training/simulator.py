from __future__ import annotations

from dataclasses import dataclass

from mffd.config import ExperimentConfig
from mffd.federated.client import FedMCPAClient
from mffd.federated.server import FedMCPAServer


@dataclass(slots=True)
class SimulationResult:
    history: list[dict[str, float]]
    personalized_clients: dict[str, dict[str, object]]


class FederatedSimulation:
    def __init__(
        self,
        server: FedMCPAServer,
        clients: list[FedMCPAClient],
        config: ExperimentConfig,
    ) -> None:
        self.server = server
        self.clients = clients
        self.config = config

    def run(self) -> SimulationResult:
        history: list[dict[str, float]] = []
        for round_index in range(1, self.config.federated.rounds + 1):
            updates = [
                client.fit(self.server.global_model, self.server.global_references)
                for client in self.clients
            ]
            server_metrics = self.server.aggregate(updates)

            history.append(
                {
                    "round": float(round_index),
                    "client_loss": sum(update.metrics["loss"] for update in updates) / max(len(updates), 1),
                    "client_accuracy": sum(update.metrics["accuracy"] for update in updates) / max(len(updates), 1),
                    "alignment_loss": server_metrics["alignment_loss"],
                    "num_full_clients": server_metrics["num_full_clients"],
                    "num_missing_clients": server_metrics["num_missing_clients"],
                }
            )

        personalized = {
            client.client_id: {
                "client_type": client.client_type,
                "available_modalities": list(client.bundle.available_modalities),
            }
            for client in self.clients
        }
        return SimulationResult(history=history, personalized_clients=personalized)