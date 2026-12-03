"""
Flower Federated Learning Server.
Aggregates models from clients using Federated Averaging (FedAvg).
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import Metrics

logger = logging.getLogger(__name__)


def fit_metrics_aggregation_fn(results: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate training metrics (e.g., training loss) across clients."""
    if not results:
        return {}
    
    total_examples = sum([num_examples for num_examples, _ in results])
    weighted_loss = sum([num_examples * m.get("loss", 0) for num_examples, m in results])
    
    return {"loss": weighted_loss / total_examples}


def evaluate_metrics_aggregation_fn(results: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate evaluation metrics across clients."""
    if not results:
        return {}
    
    total_examples = sum([num_examples for num_examples, _ in results])
    weighted_loss = sum([num_examples * m.get("val_loss", 0) for num_examples, m in results])
    
    aggregated_loss = weighted_loss / total_examples
    logger.info(f"Global Aggregated Validation Loss: {aggregated_loss:.6f}")
    return {"val_loss": aggregated_loss}


def start_server(
    server_address: str = "0.0.0.0:8080",
    num_rounds: int = 10,
    min_clients: int = 2
):
    """Start the Flower server to aggregate IoT anomaly detection models."""
    logger.info(f"Starting FedGuard FL Server on {server_address}")
    logger.info(f"Rounds: {num_rounds}, Min Clients: {min_clients}")

    # Define the Federated Averaging strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,  # Sample 100% of available clients for training
        fraction_evaluate=1.0,  # Sample 100% of available clients for evaluation
        min_fit_clients=min_clients,  # Never start training without enough clients
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,  # Wait until this many clients are connected
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
        initial_parameters=None,
    )

    # Start the server
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
    
    logger.info("Federated Learning completed.")
