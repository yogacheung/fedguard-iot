"""
Flower Federated Learning Client.
Trains the autoencoder locally and applies Differential Privacy noise before aggregation.
"""

import logging
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np

from ..detection.autoencoder import AnomalyDetector
from ..datasets.loaders import load_dataset

logger = logging.getLogger(__name__)


class FedGuardClient(fl.client.NumPyClient):
    """
    Flower client that trains the local AnomalyDetector on local data.
    """
    def __init__(self, detector: AnomalyDetector, x_train: np.ndarray, x_val: np.ndarray, dp_sigma: float = 0.01):
        self.detector = detector
        self.x_train = x_train
        self.x_val = x_val
        self.dp_sigma = dp_sigma  # Differential Privacy noise multiplier

    def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
        """Return the local model weights."""
        return self.detector.get_weights()

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Update local model with global parameters from the server."""
        self.detector.set_weights(parameters)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        """Train the model locally and return updated weights with DP noise."""
        # 1. Update local model with global parameters
        self.set_parameters(parameters)
        
        # 2. Train locally for a few epochs (e.g., 5 per FL round)
        epochs = int(config.get("epochs", 5))
        batch_size = int(config.get("batch_size", 32))
        
        logger.info(f"Training locally for {epochs} epochs...")
        losses = self.detector.fit(self.x_train, epochs=epochs, batch_size=batch_size)
        
        # 3. Get updated weights
        updated_weights = self.detector.get_weights()
        
        # 4. Apply Differential Privacy (Gaussian noise)
        if self.dp_sigma > 0:
            logger.debug(f"Applying DP noise (sigma={self.dp_sigma}) to gradients")
            noisy_weights = []
            for w in updated_weights:
                noise = np.random.normal(0, self.dp_sigma, w.shape)
                noisy_weights.append(w + noise)
            updated_weights = noisy_weights

        # 5. Return updated weights, number of local samples, and metrics
        return updated_weights, len(self.x_train), {"loss": losses[-1]}

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[float, int, Dict]:
        """Evaluate the global model on local validation data."""
        self.set_parameters(parameters)
        loss = self.detector.evaluate(self.x_val)
        logger.info(f"Local evaluation loss: {loss:.6f}")
        return float(loss), len(self.x_val), {"val_loss": float(loss)}


def start_client(server_address: str = "127.0.0.1:8080", client_id: str = "client-1", dp_sigma: float = 0.01):
    """Start the Flower client."""
    logger.info(f"Starting FedGuard FL Client '{client_id}' connecting to {server_address}")
    
    # Load dataset
    logger.info("Loading local dataset...")
    x_train, x_val = load_dataset(name="synthetic", num_samples=5000)
    
    # Initialize model
    detector = AnomalyDetector(input_dim=x_train.shape[1])
    
    # Start Flower client
    client = FedGuardClient(detector, x_train, x_val, dp_sigma=dp_sigma)
    fl.client.start_numpy_client(
        server_address=server_address,
        client=client,
    )
